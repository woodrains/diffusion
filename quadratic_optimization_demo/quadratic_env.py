import numpy as np
import torch
from typing import Tuple, Dict, Any


class QuadraticOptimizationEnv:
    """
    Overview:
        二次函数优化环境，目标是找到二次函数 f(x) = sum((x - target)^2) 的最小值
        状态：当前参数位置 (x坐标)
        动作：参数更新方向和步长
        奖励：二次函数的负值（最小化目标）
    """
    
    def __init__(self, dim: int = 2, target: np.ndarray = None, max_steps: int = 100):
        """
        Arguments:
            dim (:obj:`int`): 参数空间维度
            target (:obj:`np.ndarray`): 二次函数的最优点
            max_steps (:obj:`int`): 最大步数
        """
        self.dim = dim
        self.target = target if target is not None else np.array([1.0, -0.5])  # 目标最优点
        self.max_steps = max_steps
        
        # 环境参数
        self.action_space_size = dim  # 动作空间大小等于参数维度
        self.observation_space_size = dim  # 观测空间大小等于参数维度
        self.action_bounds = (-2.0, 2.0)  # 动作边界
        self.state_bounds = (-5.0, 5.0)   # 状态边界
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """重置环境到初始状态"""
        # 随机初始化参数位置
        self.current_state = np.random.uniform(
            low=self.state_bounds[0], 
            high=self.state_bounds[1], 
            size=self.dim
        )
        self.step_count = 0
        return self.current_state.copy()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行一步动作
        Arguments:
            action (:obj:`np.ndarray`): 动作，表示参数更新方向
        Returns:
            next_state, reward, done, info
        """
        # 限制动作范围
        action = np.clip(action, self.action_bounds[0], self.action_bounds[1])
        
        # 更新状态（参数位置）
        self.current_state = self.current_state + action * 0.1  # 学习率0.1
        
        # 限制状态范围
        self.current_state = np.clip(
            self.current_state, 
            self.state_bounds[0], 
            self.state_bounds[1]
        )
        
        # 计算奖励：二次函数的负值（因为要最小化）
        distance_to_target = np.sum((self.current_state - self.target) ** 2)
        reward = -distance_to_target  # 负值，距离目标越近奖励越高
        
        # 判断是否结束
        self.step_count += 1
        done = (self.step_count >= self.max_steps) or (distance_to_target < 0.01)
        
        info = {
            'distance_to_target': distance_to_target,
            'target': self.target.copy(),
            'step_count': self.step_count
        }
        
        return self.current_state.copy(), reward, done, info
    
    def render(self):
        """打印当前状态"""
        distance = np.sum((self.current_state - self.target) ** 2)
        print(f"Step {self.step_count}: State={self.current_state}, "
              f"Target={self.target}, Distance={distance:.4f}")
    
    def evaluate(self, policy, num_episodes: int = 10):
        """
        评估策略性能
        Arguments:
            policy: 策略函数
            num_episodes: 评估回合数
        """
        total_returns = []
        
        for episode in range(num_episodes):
            state = self.reset()
            total_return = 0.0
            done = False
            
            while not done:
                # 策略输出动作
                action = policy(state)
                if isinstance(action, torch.Tensor):
                    action = action.cpu().detach().numpy()
                
                # 执行动作
                next_state, reward, done, info = self.step(action)
                total_return += reward
                state = next_state
            
            total_returns.append(total_return)
        
        return [{"total_return": np.mean(total_returns)}]


# 创建环境实例的工厂函数
def create_quadratic_env(config=None):
    """创建二次函数优化环境"""
    if config is None:
        return QuadraticOptimizationEnv()
    else:
        return QuadraticOptimizationEnv(
            dim=config.get('dim', 2),
            target=config.get('target', None),
            max_steps=config.get('max_steps', 100)
        ) 