"""
Eyeriss数据加载器：从sampled_episodes_32离线数据构建训练集
"""
import os
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional


class EyerissOfflineDataset(Dataset):
    """从Eyeriss预处理的npz文件构建训练集"""
    
    def __init__(self, 
                 npz_path: str,
                 action_dim: int = 336,
                 state_dim: int = 252):
        """
        Args:
            npz_path: 预处理的soter_extracted_data.npz文件路径
            action_dim: 动作维度
            state_dim: 状态维度  
        """
        self.npz_path = npz_path
        self.action_dim = action_dim
        self.state_dim = state_dim
        
        # 加载预处理数据
        self._load_data()
        
        print(f"[EyerissOfflineDataset] 加载 {len(self.states)} 个episodes")
    
    def _load_data(self):
        """加载预处理的npz数据"""
        if not os.path.exists(self.npz_path):
            print(f"[错误] 数据文件不存在: {self.npz_path}")
            self.states = np.array([])
            self.actions = np.array([])
            self.rewards = np.array([])
            return
            
        try:
            data = np.load(self.npz_path)
            states = data['states']      # 期望 (N, 252) 或 (N, 42, 6)
            actions = data['actions']    # 期望 (N, 336) 或 (N, 42, 8)
            rewards = data.get('rewards', np.zeros(len(states)))  # (N,)
            
            print(f"原始数据形状: states={states.shape}, actions={actions.shape}")
            
            # 如果是3D，扁平化为2D
            if len(states.shape) == 3:
                states = states.reshape(states.shape[0], -1)
            if len(actions.shape) == 3:
                actions = actions.reshape(actions.shape[0], -1)
            
            print(f"扁平化后: states={states.shape}, actions={actions.shape}")
            
            # 验证维度
            if states.shape[1] != self.state_dim:
                print(f"[警告] 状态维度不匹配: {states.shape[1]} != {self.state_dim}")
            if actions.shape[1] != self.action_dim:
                print(f"[警告] 动作维度不匹配: {actions.shape[1]} != {self.action_dim}")
                # 如果动作维度不匹配，尝试调整
                if actions.shape[1] < self.action_dim:
                    # 填充0
                    padding = np.zeros((actions.shape[0], self.action_dim - actions.shape[1]))
                    actions = np.concatenate([actions, padding], axis=1)
                    print(f"填充后动作维度: {actions.shape}")
                elif actions.shape[1] > self.action_dim:
                    # 截断
                    actions = actions[:, :self.action_dim]
                    print(f"截断后动作维度: {actions.shape}")
            
            self.states = states
            self.actions = actions
            self.rewards = rewards
            
        except Exception as e:
            print(f"[错误] 加载数据失败: {e}")
            self.states = np.array([])
            self.actions = np.array([])
            self.rewards = np.array([])
    
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return {
            'state': torch.tensor(self.states[idx], dtype=torch.float32),
            'action': torch.tensor(self.actions[idx], dtype=torch.float32),
            'reward': torch.tensor(self.rewards[idx], dtype=torch.float32)
        }


def create_eyeriss_dataloader(npz_path: str, 
                             batch_size: int = 32,
                             shuffle: bool = True,
                             **kwargs) -> DataLoader:
    """创建Eyeriss数据加载器"""
    dataset = EyerissOfflineDataset(npz_path, **kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


if __name__ == "__main__":
    # 测试数据加载器
    npz_path = "/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz"
    
    # 创建数据集
    dataset = EyerissOfflineDataset(npz_path)
    print(f"数据集大小: {len(dataset)}")
    
    # 测试单个样本
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"样本结构: {list(sample.keys())}")
        print(f"状态形状: {sample['state'].shape}")
        print(f"动作形状: {sample['action'].shape}")
        print(f"奖励: {sample['reward'].item()}")
    
    # 测试DataLoader
    dataloader = create_eyeriss_dataloader(npz_path, batch_size=8)
    for batch in dataloader:
        print(f"批次状态形状: {batch['state'].shape}")
        print(f"批次动作形状: {batch['action'].shape}")
        print(f"批次奖励形状: {batch['reward'].shape}")
        break
