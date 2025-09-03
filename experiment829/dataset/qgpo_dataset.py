# -*- coding: utf-8 -*-
"""
QGPO数据集 - 用于QGPO算法的数据集处理
QGPO Dataset - Dataset processing for QGPO algorithm
"""

import torch
import torch.nn as nn
import numpy as np
import pickle
import h5py
import json
import os
from typing import Dict, List, Tuple, Optional, Union, Any
from torch.utils.data import Dataset, DataLoader
from easydict import EasyDict
import logging
from collections import defaultdict

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrajectoryBuffer:
    """
    轨迹缓冲区 - 存储和管理强化学习轨迹
    Trajectory Buffer - Store and manage reinforcement learning trajectories
    """
    
    def __init__(self, max_size: int = 100000, state_dim: int = None, action_dim: int = None):
        self.max_size = max_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ptr = 0
        self.size = 0
        
        # 初始化缓冲区
        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.next_states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)
        
        # 轨迹信息
        self.trajectory_starts = []  # 每个轨迹的起始索引
        self.trajectory_lengths = []  # 每个轨迹的长度
        
    def add_transition(self, state: np.ndarray, action: np.ndarray, reward: float,
                      next_state: np.ndarray, done: bool):
        """
        添加单个转移
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否终止
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        
    def add_trajectory(self, trajectory: Dict[str, np.ndarray]):
        """
        添加完整轨迹
        
        Args:
            trajectory: 包含states, actions, rewards, next_states, dones的字典
        """
        traj_length = len(trajectory['states'])
        start_idx = self.ptr
        
        for i in range(traj_length):
            self.add_transition(
                trajectory['states'][i],
                trajectory['actions'][i],
                trajectory['rewards'][i],
                trajectory['next_states'][i],
                trajectory['dones'][i]
            )
            
        # 记录轨迹信息
        self.trajectory_starts.append(start_idx)
        self.trajectory_lengths.append(traj_length)
        
    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """
        随机采样批次数据
        
        Args:
            batch_size: 批次大小
            
        Returns:
            Dict: 包含采样数据的字典
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return {
            'states': torch.FloatTensor(self.states[indices]),
            'actions': torch.FloatTensor(self.actions[indices]),
            'rewards': torch.FloatTensor(self.rewards[indices]),
            'next_states': torch.FloatTensor(self.next_states[indices]),
            'dones': torch.FloatTensor(self.dones[indices])
        }
        
    def sample_trajectory(self) -> Dict[str, np.ndarray]:
        """
        随机采样一条完整轨迹
        
        Returns:
            Dict: 轨迹数据
        """
        if not self.trajectory_starts:
            raise ValueError("No trajectories available")
            
        # 随机选择一条轨迹
        traj_idx = np.random.randint(0, len(self.trajectory_starts))
        start_idx = self.trajectory_starts[traj_idx]
        length = self.trajectory_lengths[traj_idx]
        
        # 处理环形缓冲区的索引
        if start_idx + length <= self.max_size:
            indices = np.arange(start_idx, start_idx + length)
        else:
            # 轨迹跨越缓冲区边界
            part1 = np.arange(start_idx, self.max_size)
            part2 = np.arange(0, length - len(part1))
            indices = np.concatenate([part1, part2])
            
        return {
            'states': self.states[indices],
            'actions': self.actions[indices],
            'rewards': self.rewards[indices],
            'next_states': self.next_states[indices],
            'dones': self.dones[indices]
        }
        
    def get_statistics(self) -> Dict[str, float]:
        """
        获取数据集统计信息
        
        Returns:
            Dict: 统计信息
        """
        if self.size == 0:
            return {}
            
        return {
            'size': self.size,
            'num_trajectories': len(self.trajectory_starts),
            'avg_trajectory_length': np.mean(self.trajectory_lengths) if self.trajectory_lengths else 0,
            'avg_reward': np.mean(self.rewards[:self.size]),
            'std_reward': np.std(self.rewards[:self.size]),
            'avg_state_norm': np.mean(np.linalg.norm(self.states[:self.size], axis=1)),
            'avg_action_norm': np.mean(np.linalg.norm(self.actions[:self.size], axis=1))
        }


class QGPODataset(Dataset):
    """
    QGPO数据集 - PyTorch数据集类
    QGPO Dataset - PyTorch dataset class
    """
    
    def __init__(self, config: EasyDict, mode: str = "train"):
        super().__init__()
        self.config = config
        self.mode = mode
        self.device = torch.device(config.device) if isinstance(config.device, str) else config.device
        
        # 数据存储
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.returns = []  # 累积回报
        self.advantages = []  # 优势函数
        
        # 轨迹信息
        self.trajectory_indices = []  # 每个样本所属的轨迹索引
        self.trajectory_positions = []  # 每个样本在轨迹中的位置
        
        # 数据预处理参数
        self.state_mean = None
        self.state_std = None
        self.action_mean = None
        self.action_std = None
        self.reward_mean = None
        self.reward_std = None
        
        # 加载数据
        self._load_data()
        
        # 数据预处理
        if config.dataset.normalize:
            self._normalize_data()
            
        # 计算累积回报和优势
        if config.dataset.compute_returns:
            self._compute_returns()
            
        logger.info(f"Dataset loaded: {len(self)} samples, mode: {mode}")
        
    def _load_data(self):
        """
        加载数据
        """
        data_path = self.config.dataset.data_path
        
        if self.mode == "train":
            data_files = self.config.dataset.train_files
        elif self.mode == "val":
            data_files = self.config.dataset.val_files
        elif self.mode == "test":
            data_files = self.config.dataset.test_files
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
            
        for file_path in data_files:
            full_path = os.path.join(data_path, file_path)
            self._load_single_file(full_path)
            
    def _load_single_file(self, file_path: str):
        """
        加载单个数据文件
        
        Args:
            file_path: 文件路径
        """
        if not os.path.exists(file_path):
            logger.warning(f"Data file not found: {file_path}")
            return
            
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == '.pkl':
            self._load_pickle_file(file_path)
        elif file_ext == '.h5' or file_ext == '.hdf5':
            self._load_h5_file(file_path)
        elif file_ext == '.json':
            self._load_json_file(file_path)
        elif file_ext == '.npz':
            self._load_npz_file(file_path)
        else:
            logger.warning(f"Unsupported file format: {file_ext}")
            
    def _load_pickle_file(self, file_path: str):
        """
        加载pickle文件
        
        Args:
            file_path: 文件路径
        """
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            
        self._process_loaded_data(data)
        
    def _load_h5_file(self, file_path: str):
        """
        加载HDF5文件
        
        Args:
            file_path: 文件路径
        """
        with h5py.File(file_path, 'r') as f:
            data = {
                'states': f['states'][:],
                'actions': f['actions'][:],
                'rewards': f['rewards'][:],
                'next_states': f['next_states'][:],
                'dones': f['dones'][:]
            }
            
        self._process_loaded_data(data)
        
    def _load_json_file(self, file_path: str):
        """
        加载JSON文件
        
        Args:
            file_path: 文件路径
        """
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # 转换为numpy数组
        for key in ['states', 'actions', 'rewards', 'next_states', 'dones']:
            if key in data:
                data[key] = np.array(data[key], dtype=np.float32)
                
        self._process_loaded_data(data)
        
    def _load_npz_file(self, file_path: str):
        """
        加载NPZ文件
        
        Args:
            file_path: 文件路径
        """
        data = np.load(file_path)
        data_dict = {key: data[key] for key in data.files}
        self._process_loaded_data(data_dict)
        
    def _process_loaded_data(self, data: Dict[str, np.ndarray]):
        """
        处理加载的数据
        
        Args:
            data: 数据字典
        """
        # 检查数据完整性
        required_keys = ['states', 'actions', 'rewards', 'next_states', 'dones']
        for key in required_keys:
            if key not in data:
                logger.error(f"Missing key in data: {key}")
                return
                
        # 检查数据形状一致性
        data_length = len(data['states'])
        for key in required_keys:
            if len(data[key]) != data_length:
                logger.error(f"Inconsistent data length for key: {key}")
                return
                
        # 添加到数据集
        trajectory_idx = len(self.trajectory_indices)
        
        for i in range(data_length):
            self.states.append(data['states'][i])
            self.actions.append(data['actions'][i])
            self.rewards.append(data['rewards'][i])
            self.next_states.append(data['next_states'][i])
            self.dones.append(data['dones'][i])
            
            self.trajectory_indices.append(trajectory_idx)
            self.trajectory_positions.append(i)
            
        logger.info(f"Loaded trajectory with {data_length} transitions")
        
    def _normalize_data(self):
        """
        数据标准化
        """
        # 转换为numpy数组
        states = np.array(self.states)
        actions = np.array(self.actions)
        rewards = np.array(self.rewards)
        
        # 计算统计量
        self.state_mean = np.mean(states, axis=0)
        self.state_std = np.std(states, axis=0) + 1e-8
        
        self.action_mean = np.mean(actions, axis=0)
        self.action_std = np.std(actions, axis=0) + 1e-8
        
        self.reward_mean = np.mean(rewards)
        self.reward_std = np.std(rewards) + 1e-8
        
        # 标准化数据
        for i in range(len(self.states)):
            self.states[i] = (self.states[i] - self.state_mean) / self.state_std
            self.next_states[i] = (self.next_states[i] - self.state_mean) / self.state_std
            self.actions[i] = (self.actions[i] - self.action_mean) / self.action_std
            self.rewards[i] = (self.rewards[i] - self.reward_mean) / self.reward_std
            
        logger.info("Data normalization completed")
        
    def _compute_returns(self):
        """
        计算累积回报和优势函数
        """
        gamma = self.config.dataset.gamma
        
        # 按轨迹分组
        trajectories = defaultdict(list)
        for i, traj_idx in enumerate(self.trajectory_indices):
            trajectories[traj_idx].append(i)
            
        # 为每个轨迹计算回报
        self.returns = [0.0] * len(self.states)
        self.advantages = [0.0] * len(self.states)
        
        for traj_idx, indices in trajectories.items():
            # 计算累积回报
            returns = []
            G = 0
            for i in reversed(indices):
                G = self.rewards[i] + gamma * G * (1 - self.dones[i])
                returns.append(G)
            returns.reverse()
            
            # 存储回报
            for i, idx in enumerate(indices):
                self.returns[idx] = returns[i]
                
            # 计算优势函数 (简化版本，使用TD误差)
            for i, idx in enumerate(indices):
                if i < len(indices) - 1:
                    next_idx = indices[i + 1]
                    td_error = self.rewards[idx] + gamma * self.returns[next_idx] * (1 - self.dones[idx]) - self.returns[idx]
                    self.advantages[idx] = td_error
                else:
                    self.advantages[idx] = 0.0
                    
        logger.info("Returns and advantages computation completed")
        
    def __len__(self) -> int:
        """
        数据集大小
        
        Returns:
            int: 数据集大小
        """
        return len(self.states)
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单个样本
        
        Args:
            idx: 样本索引
            
        Returns:
            Dict: 样本数据
        """
        sample = {
            'state': torch.FloatTensor(self.states[idx]),
            'action': torch.FloatTensor(self.actions[idx]),
            'reward': torch.FloatTensor([self.rewards[idx]]),
            'next_state': torch.FloatTensor(self.next_states[idx]),
            'done': torch.FloatTensor([self.dones[idx]]),
            'trajectory_idx': torch.LongTensor([self.trajectory_indices[idx]]),
            'position': torch.LongTensor([self.trajectory_positions[idx]])
        }
        
        # 添加回报和优势（如果计算了）
        if self.returns:
            sample['return'] = torch.FloatTensor([self.returns[idx]])
            
        if self.advantages:
            sample['advantage'] = torch.FloatTensor([self.advantages[idx]])
            
        return sample
        
    def get_dataloader(self, batch_size: int, shuffle: bool = True, 
                      num_workers: int = 0) -> DataLoader:
        """
        获取数据加载器
        
        Args:
            batch_size: 批次大小
            shuffle: 是否打乱
            num_workers: 工作进程数
            
        Returns:
            DataLoader: 数据加载器
        """
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
    def save_normalization_params(self, file_path: str):
        """
        保存标准化参数
        
        Args:
            file_path: 文件路径
        """
        params = {
            'state_mean': self.state_mean,
            'state_std': self.state_std,
            'action_mean': self.action_mean,
            'action_std': self.action_std,
            'reward_mean': self.reward_mean,
            'reward_std': self.reward_std
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(params, f)
            
        logger.info(f"Normalization parameters saved to {file_path}")
        
    def load_normalization_params(self, file_path: str):
        """
        加载标准化参数
        
        Args:
            file_path: 文件路径
        """
        with open(file_path, 'rb') as f:
            params = pickle.load(f)
            
        self.state_mean = params['state_mean']
        self.state_std = params['state_std']
        self.action_mean = params['action_mean']
        self.action_std = params['action_std']
        self.reward_mean = params['reward_mean']
        self.reward_std = params['reward_std']
        
        logger.info(f"Normalization parameters loaded from {file_path}")
        
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据集统计信息
        
        Returns:
            Dict: 统计信息
        """
        if len(self.states) == 0:
            return {}
            
        states = np.array(self.states)
        actions = np.array(self.actions)
        rewards = np.array(self.rewards)
        
        stats = {
            'num_samples': len(self.states),
            'num_trajectories': len(set(self.trajectory_indices)),
            'state_dim': states.shape[1] if len(states.shape) > 1 else 1,
            'action_dim': actions.shape[1] if len(actions.shape) > 1 else 1,
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'avg_episode_length': len(self.states) / len(set(self.trajectory_indices)),
        }
        
        if self.returns:
            returns = np.array(self.returns)
            stats.update({
                'avg_return': np.mean(returns),
                'std_return': np.std(returns),
                'min_return': np.min(returns),
                'max_return': np.max(returns)
            })
            
        return stats


class DatasetManager:
    """
    数据集管理器 - 管理多个数据集和数据加载
    Dataset Manager - Manage multiple datasets and data loading
    """
    
    def __init__(self, config: EasyDict):
        self.config = config
        self.datasets = {}
        self.dataloaders = {}
        
        # 创建数据集
        self._create_datasets()
        
        # 创建数据加载器
        self._create_dataloaders()
        
    def _create_datasets(self):
        """
        创建数据集
        """
        for mode in ['train', 'val', 'test']:
            if hasattr(self.config.dataset, f'{mode}_files'):
                self.datasets[mode] = QGPODataset(self.config, mode=mode)
                logger.info(f"Created {mode} dataset with {len(self.datasets[mode])} samples")
                
    def _create_dataloaders(self):
        """
        创建数据加载器
        """
        for mode, dataset in self.datasets.items():
            # 跳过空数据集
            if len(dataset) == 0:
                logger.warning(f"Skipping dataloader creation for empty {mode} dataset")
                continue
                
            batch_size = self.config.dataset.batch_size
            shuffle = (mode == 'train')
            num_workers = self.config.dataset.num_workers
            
            self.dataloaders[mode] = dataset.get_dataloader(
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers
            )
            
    def get_dataset(self, mode: str) -> QGPODataset:
        """
        获取数据集
        
        Args:
            mode: 数据集模式
            
        Returns:
            QGPODataset: 数据集
        """
        return self.datasets.get(mode)
        
    def get_dataloader(self, mode: str) -> DataLoader:
        """
        获取数据加载器
        
        Args:
            mode: 数据集模式
            
        Returns:
            DataLoader: 数据加载器
        """
        return self.dataloaders.get(mode)
        
    def get_statistics(self) -> Dict[str, Dict[str, Any]]:
        """
        获取所有数据集的统计信息
        
        Returns:
            Dict: 统计信息
        """
        stats = {}
        for mode, dataset in self.datasets.items():
            stats[mode] = dataset.get_statistics()
        return stats


if __name__ == "__main__":
    # 测试数据集
    from config import get_config
    
    config = get_config("debug")
    
    # 创建数据集管理器
    dataset_manager = DatasetManager(config)
    
    # 获取统计信息
    stats = dataset_manager.get_statistics()
    print("Dataset Statistics:")
    for mode, stat in stats.items():
        print(f"  {mode}: {stat}")
        
    # 测试数据加载
    train_loader = dataset_manager.get_dataloader('train')
    if train_loader:
        for batch in train_loader:
            print(f"Batch shapes:")
            for key, value in batch.items():
                print(f"  {key}: {value.shape}")
            break