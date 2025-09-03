#!/usr/bin/env python3

import numpy as np
import torch
from typing import Dict, Any, Tuple
from easydict import EasyDict
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.torch_utils import to_ndarray, to_tensor
from ding.utils import ENV_REGISTRY


@ENV_REGISTRY.register('quadratic_opt')
class QuadraticOptimizationDingEnv(BaseEnv):
    """
    Overview:
        DI-engine兼容的二次函数优化环境
        目标是找到二次函数 f(x) = sum((x - target)^2) 的最小值
        状态：当前参数位置 (x坐标)
        动作：参数更新方向和步长  
        奖励：二次函数的负值（最小化目标）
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
        self.target = np.array(cfg.get('target', [1.0, -0.5]))
        self.max_steps = cfg.get('max_steps', 100)
        self.action_bounds = cfg.get('action_bounds', [-2.0, 2.0])
        self.state_bounds = cfg.get('state_bounds', [-5.0, 5.0])
        self.learning_rate = cfg.get('learning_rate', 0.1)
        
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
                'min': -100.0,
                'max': 0.0,
                'dtype': np.float32,
            }
        })

    def reset(self) -> BaseEnvTimestep:
        """重置环境到初始状态"""
        if not self._init_flag:
            self._init_flag = True
            
        # 随机初始化参数位置
        self.current_state = np.random.uniform(
            low=self.state_bounds[0],
            high=self.state_bounds[1],
            size=self.dim
        ).astype(np.float32)
        
        self.step_count = 0
        
        obs = to_ndarray(self.current_state)
        return BaseEnvTimestep(obs, 0.0, False, {'target': self.target.copy()})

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
        
        # 更新状态（参数位置）
        self.current_state = self.current_state + action * self.learning_rate
        
        # 限制状态范围
        self.current_state = np.clip(
            self.current_state,
            self.state_bounds[0], 
            self.state_bounds[1]
        ).astype(np.float32)
        
        # 计算奖励：二次函数的负值（因为要最小化）
        distance_to_target = np.sum((self.current_state - self.target) ** 2)
        reward = -distance_to_target  # 负值，距离目标越近奖励越高
        
        # 判断是否结束
        self.step_count += 1
        done = (self.step_count >= self.max_steps) or (distance_to_target < 0.01)
        
        info = {
            'distance_to_target': float(distance_to_target),
            'target': self.target.copy(),
            'step_count': self.step_count,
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
        return "QuadraticOptimizationDingEnv"
    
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