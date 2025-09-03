#!/usr/bin/env python3

import numpy as np
import torch
from typing import Dict, Any, Tuple
from easydict import EasyDict
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.torch_utils import to_ndarray, to_tensor
from ding.utils import ENV_REGISTRY


@ENV_REGISTRY.register('complex_opt')
class ComplexOptimizationDingEnv(BaseEnv):
    """
    Overview:
        DI-engine兼容的复杂优化环境 - 基于Rastrigin函数
        Rastrigin函数: f(x) = A*n + sum(xi^2 - A*cos(2*pi*xi))
        这是一个高度多峰的函数，具有大量的局部最优点
        全局最优点在原点 (0, 0)，最优值为 0
        
        状态：当前参数位置 (x坐标)
        动作：参数更新方向和步长  
        奖励：函数值的负值（最小化目标）
    """
    
    def __init__(self, cfg: dict):
        """
        Arguments:
            cfg (:obj:`dict`): 环境配置
        """
        self._cfg = cfg
        self._init_flag = False
        
        # 环境参数
        self.dim = cfg.get('dim', 2)
        self.A = cfg.get('A', 10.0)  # Rastrigin函数参数
        self.max_steps = cfg.get('max_steps', 100)
        self.action_bounds = cfg.get('action_bounds', [-1.0, 1.0])  # 减小动作范围
        self.state_bounds = cfg.get('state_bounds', [-5.12, 5.12])  # Rastrigin函数标准范围
        self.learning_rate = cfg.get('learning_rate', 0.05)  # 减小学习率
        
        # 添加噪声参数
        self.noise_scale = cfg.get('noise_scale', 0.1)
        
        # DI-engine要求的空间定义
        self._action_space = EasyDict({
            'shape': (self.dim,),
            'value': {
                'min': self.action_bounds[0],
                'max': self.action_bounds[1],
                'dtype': np.float32,
            }
        })
        
        self._observation_space = EasyDict({
            'shape': (self.dim,),
            'value': {
                'min': self.state_bounds[0],
                'max': self.state_bounds[1], 
                'dtype': np.float32,
            }
        })
        
        self._reward_space = EasyDict({
            'value': {
                'min': -200.0,  # 更大的奖励范围
                'max': 0.0,
                'dtype': np.float32,
            }
        })

    def rastrigin_function(self, x):
        """
        计算Rastrigin函数值
        f(x) = A*n + sum(xi^2 - A*cos(2*pi*xi))
        全局最优点: x = 0, f(0) = 0
        """
        A = self.A
        n = len(x)
        sum_term = np.sum(x**2 - A * np.cos(2 * np.pi * x))
        return A * n + sum_term
    
    def sphere_function(self, x):
        """
        简化的球函数，用于对比
        f(x) = sum(xi^2)
        """
        return np.sum(x**2)
    
    def ackley_function(self, x):
        """
        Ackley函数 - 另一个复杂的多峰函数
        """
        a, b, c = 20, 0.2, 2*np.pi
        n = len(x)
        sum1 = np.sum(x**2)
        sum2 = np.sum(np.cos(c * x))
        
        term1 = -a * np.exp(-b * np.sqrt(sum1 / n))
        term2 = -np.exp(sum2 / n)
        return term1 + term2 + a + np.e

    def reset(self) -> BaseEnvTimestep:
        """重置环境到初始状态"""
        if not self._init_flag:
            self._init_flag = True
            
        # 随机初始化参数位置（远离最优点以增加难度）
        self.current_state = np.random.uniform(
            low=-4.0,
            high=4.0,
            size=self.dim
        ).astype(np.float32)
        
        self.step_count = 0
        self.best_value = float('inf')
        self.trajectory_values = []
        
        obs = to_ndarray(self.current_state)
        return BaseEnvTimestep(obs, 0.0, False, {'function_value': self.rastrigin_function(self.current_state)})

    def step(self, action: np.ndarray) -> BaseEnvTimestep:
        """
        执行一步动作
        Arguments:
            action (:obj:`np.ndarray`): 动作，表示参数更新方向
        Returns:
            BaseEnvTimestep containing next_state, reward, done, info
        """
        action = to_ndarray(action).astype(np.float32)
        
        # 限制动作范围
        action = np.clip(action, self.action_bounds[0], self.action_bounds[1])
        
        # 添加探索噪声
        noise = np.random.normal(0, self.noise_scale * self.learning_rate, size=action.shape)
        
        # 更新状态（参数位置）
        self.current_state = self.current_state + (action + noise) * self.learning_rate
        
        # 限制状态范围
        self.current_state = np.clip(
            self.current_state,
            self.state_bounds[0], 
            self.state_bounds[1]
        ).astype(np.float32)
        
        # 计算函数值
        function_value = self.rastrigin_function(self.current_state)
        self.trajectory_values.append(function_value)
        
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
            'step_count': self.step_count,
            'improvement_bonus': float(improvement_bonus),
            'proximity_bonus': float(proximity_bonus),
            'final_eval_reward': reward if done else None
        }
        
        obs = to_ndarray(self.current_state)
        return BaseEnvTimestep(obs, float(reward), done, info)
    
    def info(self) -> EasyDict:
        """返回环境信息"""
        return EasyDict({
            'agent_num': 1,
            'obs_space': self._observation_space,
            'act_space': self._action_space,
            'rew_space': self._reward_space,
            'use_wrappers': None,
        })
    
    def __repr__(self) -> str:
        return "ComplexOptimizationDingEnv(Rastrigin)"
    
    @property
    def observation_space(self) -> EasyDict:
        return self._observation_space
    
    @property
    def action_space(self) -> EasyDict:
        return self._action_space
    
    @property
    def reward_space(self) -> EasyDict:
        return self._reward_space

    def close(self) -> None:
        """关闭环境"""
        pass

    def seed(self, seed: int, dynamic_seed: bool = True) -> None:
        """设置随机种子"""
        self._seed = seed
        self._dynamic_seed = dynamic_seed
        np.random.seed(seed)

    def enable_save_replay(self, replay_path: str) -> None:
        """启用重放保存（可选）"""
        pass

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