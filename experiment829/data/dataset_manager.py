# -*- coding: utf-8 -*-
"""
DatasetManager - 数据集管理器
用于管理QGPO算法的训练数据集
"""

import torch
import torch.nn as nn
import numpy as np
import os
import pickle
import random
from typing import Dict, List, Tuple, Optional, Union, Any
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import logging

class SoterDataset(Dataset):
    """
    Soter数据集类
    用于加载和处理Soter基准测试数据
    """
    
    def __init__(self, data_path: str, config: Dict):
        """
        初始化Soter数据集
        
        Args:
            data_path: 数据路径
            config: 配置字典
        """
        self.data_path = data_path
        self.config = config
        self.trajectories = []
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        
        self._load_data()
    
    def _load_data(self):
        """
        加载数据
        """
        # 模拟数据加载过程
        # 在实际实现中，这里应该从Soter数据文件中加载真实数据
        num_trajectories = 1000
        trajectory_length = 100
        state_dim = 64
        action_dim = 8
        
        for i in range(num_trajectories):
            trajectory = {
                'states': np.random.randn(trajectory_length, state_dim).astype(np.float32),
                'actions': np.random.randn(trajectory_length, action_dim).astype(np.float32),
                'rewards': np.random.randn(trajectory_length).astype(np.float32),
                'next_states': np.random.randn(trajectory_length, state_dim).astype(np.float32),
                'dones': np.random.randint(0, 2, trajectory_length).astype(np.bool_)
            }
            self.trajectories.append(trajectory)
            
            # 展平数据用于批处理
            self.states.extend(trajectory['states'])
            self.actions.extend(trajectory['actions'])
            self.rewards.extend(trajectory['rewards'])
            self.next_states.extend(trajectory['next_states'])
            self.dones.extend(trajectory['dones'])
        
        # 转换为numpy数组
        self.states = np.array(self.states)
        self.actions = np.array(self.actions)
        self.rewards = np.array(self.rewards)
        self.next_states = np.array(self.next_states)
        self.dones = np.array(self.dones)
        
        logging.info(f"Loaded {len(self.trajectories)} trajectories with {len(self.states)} transitions")
    
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return {
            'state': torch.FloatTensor(self.states[idx]),
            'action': torch.FloatTensor(self.actions[idx]),
            'reward': torch.FloatTensor([self.rewards[idx]]),
            'next_state': torch.FloatTensor(self.next_states[idx]),
            'done': torch.BoolTensor([self.dones[idx]])
        }

class TrajectoryBuffer:
    """
    轨迹缓冲区
    用于存储和管理训练轨迹
    """
    
    def __init__(self, capacity: int = 100000):
        """
        初始化轨迹缓冲区
        
        Args:
            capacity: 缓冲区容量
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, trajectory: Dict):
        """
        添加轨迹到缓冲区
        
        Args:
            trajectory: 轨迹数据
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = trajectory
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> List[Dict]:
        """
        从缓冲区采样轨迹
        
        Args:
            batch_size: 批大小
            
        Returns:
            采样的轨迹列表
        """
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self):
        return len(self.buffer)

class DatasetManager:
    """
    数据集管理器
    负责管理QGPO算法的所有数据相关操作
    """
    
    def __init__(self, config):
        """
        初始化数据集管理器
        
        Args:
            config: 配置对象
        """
        self.config = config
        
        # 安全地获取device配置
        if hasattr(config, 'base') and hasattr(config.base, 'device'):
            self.device = config.base.device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 数据路径配置
        if hasattr(config, 'dataset'):
            self.data_path = getattr(config.dataset, 'path', '/root/Soter')
            self.batch_size = getattr(config.dataset, 'batch_size', 32)
            self.num_workers = getattr(config.dataset, 'num_workers', 4)
        else:
            self.data_path = '/root/Soter'
            self.batch_size = 32
            self.num_workers = 4
        
        # 初始化数据集和数据加载器
        self.dataset = None
        self.dataloader = None
        self.train_dataset = None  # 添加train_dataset属性
        self.trajectory_buffer = TrajectoryBuffer()
        
        self._setup_dataset()
    
    def _setup_dataset(self):
        """
        设置数据集
        """
        try:
            self.dataset = SoterDataset(self.data_path, self.config)
            # 设置train_dataset和val_dataset属性
            self.train_dataset = self.dataset
            self.val_dataset = self.dataset  # 暂时使用相同的数据集
            self.dataloader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True if self.device == 'cuda' else False
            )
            logging.info(f"Dataset setup complete. Dataset size: {len(self.dataset)}")
        except Exception as e:
            logging.error(f"Failed to setup dataset: {e}")
            raise
    
    def get_dataloader(self, split: str = 'train') -> DataLoader:
        """
        获取数据加载器
        
        Args:
            split: 数据集分割类型 ('train', 'val', 'test')
            
        Returns:
            数据加载器
        """
        # 目前只返回训练数据加载器，后续可以根据split参数返回不同的数据加载器
        return self.dataloader
    
    def get_batch(self) -> Dict[str, torch.Tensor]:
        """
        获取一个批次的数据
        
        Returns:
            批次数据字典
        """
        if self.dataloader is None:
            raise ValueError("Dataloader not initialized")
        
        # 获取数据迭代器的下一个批次
        if not hasattr(self, '_data_iter'):
            self._data_iter = iter(self.dataloader)
        
        try:
            batch = next(self._data_iter)
        except StopIteration:
            # 重新初始化迭代器
            self._data_iter = iter(self.dataloader)
            batch = next(self._data_iter)
        
        # 将数据移动到指定设备
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(self.device)
        
        return batch
    
    def add_trajectory(self, trajectory: Dict):
        """
        添加轨迹到缓冲区
        
        Args:
            trajectory: 轨迹数据
        """
        self.trajectory_buffer.push(trajectory)
    
    def sample_trajectories(self, batch_size: int) -> List[Dict]:
        """
        从缓冲区采样轨迹
        
        Args:
            batch_size: 批大小
            
        Returns:
            采样的轨迹列表
        """
        return self.trajectory_buffer.sample(batch_size)
    
    def get_dataset_info(self) -> Dict:
        """
        获取数据集信息
        
        Returns:
            数据集信息字典
        """
        if self.dataset is None:
            return {}
        
        return {
            'dataset_size': len(self.dataset),
            'num_trajectories': len(self.dataset.trajectories),
            'state_dim': self.dataset.states.shape[1] if len(self.dataset.states) > 0 else 0,
            'action_dim': self.dataset.actions.shape[1] if len(self.dataset.actions) > 0 else 0,
            'buffer_size': len(self.trajectory_buffer)
        }
    
    def reset(self):
        """
        重置数据管理器
        """
        if hasattr(self, '_data_iter'):
            del self._data_iter
        self.trajectory_buffer = TrajectoryBuffer()
        logging.info("DatasetManager reset complete")