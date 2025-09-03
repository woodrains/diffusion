import numpy as np
import torch
from typing import Tuple, Dict, Any


class RastriginOptimizationEnv:
    """
    Overview:
        Rastrigin函数优化环境，目标是找到Rastrigin函数的全局最小值
        Rastrigin函数: f(x) = A*n + sum(xi^2 - A*cos(2*pi*xi))
        全局最优点: (0, 0), 最优值: 0
        
        状态：当前参数位置 (x坐标)
        动作：参数更新方向和步长
        奖励：函数值的负值（最小化目标）
    """
    
    def __init__(self, dim: int = 2, A: float = 10.0, max_steps: int = 100):
        """
        Arguments:
            dim (:obj:`int`): 参数空间维度
            A (:obj:`float`): Rastrigin函数参数
            max_steps (:obj:`int`): 最大步数
        """
        self.dim = dim
        self.A = A
        self.max_steps = max_steps
        self.target = np.zeros(dim)  # 全局最优点 (0, 0)
        
        # 环境参数
        self.action_space_size = dim  # 动作空间大小等于参数维度
        self.observation_space_size = dim  # 观测空间大小等于参数维度
        self.action_bounds = (-1.0, 1.0)  # 动作边界（较小的步长）
        self.state_bounds = (-5.12, 5.12)   # 状态边界（Rastrigin函数标准范围）
        self.learning_rate = 0.05  # 较小的学习率
        
        self.reset()
    
    def rastrigin_function(self, x):
        """
        计算Rastrigin函数值
        f(x) = A*n + sum(xi^2 - A*cos(2*pi*xi))
        """
        A = self.A
        n = len(x)
        sum_term = np.sum(x**2 - A * np.cos(2 * np.pi * x))
        return A * n + sum_term
    
    def reset(self) -> np.ndarray:
        """重置环境到初始状态"""
        # 随机初始化参数位置（远离最优点以增加难度）
        self.current_state = np.random.uniform(
            low=-4.0, 
            high=4.0, 
            size=self.dim
        )
        self.step_count = 0
        self.best_value = float('inf')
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
        
        # 添加探索噪声
        noise = np.random.normal(0, 0.1 * self.learning_rate, size=action.shape)
        
        # 更新状态（参数位置）
        self.current_state = self.current_state + (action + noise) * self.learning_rate
        
        # 限制状态范围
        self.current_state = np.clip(
            self.current_state, 
            self.state_bounds[0], 
            self.state_bounds[1]
        )
        
        # 计算函数值
        function_value = self.rastrigin_function(self.current_state)
        
        # 计算奖励：函数值的负值（因为要最小化）
        # 添加奖励塑形以鼓励探索
        base_reward = -function_value
        
        # 如果找到更好的解，给予额外奖励
        improvement_bonus = 0
        if function_value < self.best_value:
            improvement_bonus = (self.best_value - function_value) * 0.1
            self.best_value = function_value
        
        # 距离全局最优点的奖励
        distance_to_global = np.sqrt(np.sum(self.current_state ** 2))
        proximity_bonus = max(0, (5.0 - distance_to_global) * 0.5)
        
        reward = base_reward + improvement_bonus + proximity_bonus
        
        # 判断是否结束
        self.step_count += 1
        done = (self.step_count >= self.max_steps) or (function_value < 0.1)  # 接近全局最优
        
        info = {
            'function_value': float(function_value),
            'best_value': float(self.best_value),
            'distance_to_global': float(distance_to_global),
            'target': self.target.copy(),
            'step_count': self.step_count,
            'improvement_bonus': float(improvement_bonus),
            'proximity_bonus': float(proximity_bonus),
        }
        
        return self.current_state.copy(), reward, done, info
    
    def render(self):
        """打印当前状态"""
        function_value = self.rastrigin_function(self.current_state)
        distance = np.sqrt(np.sum(self.current_state ** 2))
        print(f"Step {self.step_count}: State={self.current_state}, "
              f"Function Value={function_value:.4f}, Distance to Global={distance:.4f}")
    
    def evaluate(self, policy, num_episodes: int = 10):
        """
        评估策略性能
        Arguments:
            policy: 策略函数
            num_episodes: 评估回合数
        """
        total_returns = []
        final_values = []
        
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
            final_values.append(info['function_value'])
        
        return [{
            "total_return": np.mean(total_returns),
            "final_function_value": np.mean(final_values),
            "best_function_value": np.min(final_values),
            "success_rate": sum(1 for v in final_values if v < 1.0) / len(final_values)
        }]
    
    def get_function_landscape(self, x_range=(-5.12, 5.12), resolution=100):
        """
        生成函数景观用于可视化
        """
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(x_range[0], x_range[1], resolution)
        X, Y = np.meshgrid(x, y)
        
        Z = np.zeros_like(X)
        for i in range(resolution):
            for j in range(resolution):
                point = np.array([X[i, j], Y[i, j]])
                Z[i, j] = self.rastrigin_function(point)
        
        return X, Y, Z


# 创建环境实例的工厂函数
def create_rastrigin_env(config=None):
    """创建Rastrigin函数优化环境"""
    if config is None:
        return RastriginOptimizationEnv()
    else:
        return RastriginOptimizationEnv(
            dim=config.get('dim', 2),
            A=config.get('A', 10.0),
            max_steps=config.get('max_steps', 100)
        ) 