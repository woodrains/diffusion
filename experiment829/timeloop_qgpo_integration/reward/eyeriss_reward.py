# -*- coding: utf-8 -*-
"""
Eyeriss奖励计算器 - 桥接QGPO Diffusion Policy与Soter Eyeriss架构
Eyeriss Reward Calculator - Bridge between QGPO Diffusion Policy and Soter Eyeriss Architecture

这个模块实现了QGPO算法中diffusion模型与Soter Eyeriss架构的桥接层。
核心功能：
1. 保持与Soter Transformer policy相同的输入输出格式
2. 用QGPO的diffusion架构替代Soter的Transformer架构
3. 复用Eyeriss的Timeloop配置和奖励计算逻辑
"""

import os
import sys
import copy
import yaml
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import subprocess
import shutil
import glob
import pickle
from easydict import EasyDict

# 添加Soter Eyeriss路径
sys.path.append('/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src')

# 导入Soter Eyeriss组件
from timeloop_env import TimeloopEnv
from run_config import *

# 导入QGPO diffusion policy
sys.path.append('/root/GRL-tensortuing/experiment829')
from models.diffusion_policy import DiffusionPolicy


class EyerissDiffusionBridge(nn.Module):
    """
    Eyeriss Diffusion桥接器
    
    这个类实现了QGPO diffusion policy与Soter Eyeriss架构之间的桥接。
    它保持与Soter Transformer policy完全相同的输入输出接口，
    但内部使用QGPO的diffusion模型进行决策。
    """
    
    def __init__(self, config: EasyDict, soter_config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.soter_config = soter_config
        self.device = config.device
        
        # Soter Eyeriss参数
        self.prime2idx = soter_config['prime2idx']
        self.idx2prime = {value: key for key, value in self.prime2idx.items()}
        self.num_primes = len(self.prime2idx.keys())
        self.buffer_size_list = soter_config['buffer_size_list']
        self.buf_spmap_cstr = soter_config['buf_spmap_cstr']
        self.steps_per_level = soter_config['steps_per_level']
        self.problem_instance = soter_config['problem_instance']
        self.finished_levels = []
        
        # 状态和动作维度
        self.state_dim = self._calculate_state_dim()
        self.action_dim = self._calculate_action_dim()
        
        # 创建diffusion policy配置
        diffusion_config = EasyDict({
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'hidden_dim': config.get('hidden_dim', 256),
            'num_layers': config.get('num_layers', 4),
            'num_heads': config.get('num_heads', 8),
            'dropout': config.get('dropout', 0.1),
            'activation': config.get('activation', 'relu'),
            'backbone': config.get('backbone', 'transformer'),
            'num_timesteps': config.get('num_timesteps', 100),
            'beta_start': config.get('beta_start', 1e-4),
            'beta_end': config.get('beta_end', 0.02),
            'beta_schedule': config.get('beta_schedule', 'linear'),
            'num_sample_steps': config.get('num_sample_steps', 50),
            'guidance_scale': config.get('guidance_scale', 1.0),
            'temperature': config.get('temperature', 1.0),
            'device': self.device
        })
        
        # 创建diffusion policy
        self.diffusion_policy = DiffusionPolicy(diffusion_config)
        
        # 状态编码器 - 将Soter状态格式转换为diffusion输入
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, diffusion_config.hidden_dim),
            nn.ReLU(),
            nn.Linear(diffusion_config.hidden_dim, diffusion_config.hidden_dim),
            nn.LayerNorm(diffusion_config.hidden_dim)
        )
        
        # 动作解码器 - 将diffusion输出转换为Soter动作格式
        self.action_decoder = nn.Sequential(
            nn.Linear(self.action_dim, diffusion_config.hidden_dim),
            nn.ReLU(),
            nn.Linear(diffusion_config.hidden_dim, self.action_dim),
            nn.Tanh()  # 限制输出范围
        )
        
    def _calculate_state_dim(self) -> int:
        """
        计算状态维度
        
        基于Soter Eyeriss的状态表示：
        - trg_seq: [batch, level*7, num_primes+2]
        - trg_seq_disorder: [batch, level*7, 2*num_primes+2]
        - tile_remain_budgets: [batch, 7, num_primes]
        - 其他掩码和约束信息
        """
        num_levels = len(self.buffer_size_list)
        
        # trg_seq维度
        trg_seq_dim = num_levels * 7 * (self.num_primes + 2)
        
        # trg_seq_disorder维度
        trg_seq_disorder_dim = num_levels * 7 * (2 * self.num_primes + 2)
        
        # tile_remain_budgets维度
        tile_budgets_dim = 7 * self.num_primes
        
        # 其他状态信息（缓冲区级别、模式等）
        other_dim = 10
        
        total_dim = trg_seq_dim + trg_seq_disorder_dim + tile_budgets_dim + other_dim
        return total_dim
        
    def _calculate_action_dim(self) -> int:
        """
        计算动作维度
        
        基于Soter Eyeriss的动作输出：
        - order_action: 1维
        - tile_actions: num_primes维
        - parallel_action: 1维
        - sp_tile_actions: num_primes维
        """
        return 1 + self.num_primes + 1 + self.num_primes
        
    def reset(self):
        """重置状态"""
        self.finished_levels = []
        
    def encode_soter_state(self, trg_seq: torch.Tensor, trg_mask: torch.Tensor,
                          order_mask: torch.Tensor, tile_remain_budgets: torch.Tensor,
                          tile_masks: torch.Tensor, parallel_mask: torch.Tensor,
                          mode: int, cur_buffer_level: int, 
                          trg_seq_disorder: torch.Tensor) -> torch.Tensor:
        """
        将Soter状态编码为diffusion policy的输入格式
        
        Args:
            trg_seq: 目标序列 [batch, level*7, num_primes+2]
            trg_mask: 目标掩码
            order_mask: 顺序掩码
            tile_remain_budgets: 瓦片剩余预算
            tile_masks: 瓦片掩码
            parallel_mask: 并行掩码
            mode: 模式
            cur_buffer_level: 当前缓冲区级别
            trg_seq_disorder: 无序目标序列
            
        Returns:
            torch.Tensor: 编码后的状态 [batch, state_dim]
        """
        batch_size = trg_seq.shape[0]
        
        # 展平所有输入张量
        trg_seq_flat = trg_seq.view(batch_size, -1)
        trg_seq_disorder_flat = trg_seq_disorder.view(batch_size, -1)
        tile_budgets_flat = tile_remain_budgets.view(batch_size, -1)
        
        # 添加标量信息
        mode_tensor = torch.full((batch_size, 1), mode, dtype=torch.float32, device=self.device)
        level_tensor = torch.full((batch_size, 1), cur_buffer_level, dtype=torch.float32, device=self.device)
        
        # 拼接所有状态信息
        state_parts = [trg_seq_flat, trg_seq_disorder_flat, tile_budgets_flat, mode_tensor, level_tensor]
        
        # 处理可变长度的张量
        max_len = self.state_dim - sum(part.shape[1] for part in state_parts)
        if max_len > 0:
            padding = torch.zeros(batch_size, max_len, device=self.device)
            state_parts.append(padding)
        
        state = torch.cat(state_parts, dim=1)
        
        # 确保维度正确
        if state.shape[1] > self.state_dim:
            state = state[:, :self.state_dim]
        elif state.shape[1] < self.state_dim:
            padding = torch.zeros(batch_size, self.state_dim - state.shape[1], device=self.device)
            state = torch.cat([state, padding], dim=1)
            
        return state
        
    def decode_diffusion_action(self, action: torch.Tensor, batch_size: int,
                               cur_buffer_level: int, mode: int) -> Tuple:
        """
        将diffusion policy的输出解码为Soter动作格式
        
        Args:
            action: diffusion输出 [batch, action_dim]
            batch_size: 批大小
            cur_buffer_level: 当前缓冲区级别
            mode: 模式
            
        Returns:
            Tuple: (order_action, tile_actions, parallel_action, sp_tile_actions)
        """
        # 解码动作
        action = self.action_decoder(action)
        
        # 分割动作维度
        order_action = action[:, 0]  # [batch]
        tile_actions = action[:, 1:1+self.num_primes]  # [batch, num_primes]
        parallel_action = action[:, 1+self.num_primes]  # [batch]
        sp_tile_actions = action[:, 2+self.num_primes:]  # [batch, num_primes]
        
        # 应用Soter的固定顺序策略
        if mode % self.steps_per_level == 0:
            order_action = torch.full_like(order_action, 5)
        elif mode % self.steps_per_level == 1:
            order_action = torch.full_like(order_action, 6)
        elif mode % self.steps_per_level == 2:
            order_action = torch.full_like(order_action, 3)
        elif mode % self.steps_per_level == 3:
            order_action = torch.full_like(order_action, 4)
        elif mode % self.steps_per_level == 4:
            order_action = torch.full_like(order_action, 0)
        elif mode % self.steps_per_level == 5:
            order_action = torch.full_like(order_action, 1)
        elif mode % self.steps_per_level == 6:
            order_action = torch.full_like(order_action, 2)
            
        # 转换为整数
        order_action = order_action.long()
        
        # 将连续动作转换为离散动作
        tile_actions = torch.clamp(tile_actions * 10, 0, 15).long()  # 假设最大瓦片大小为15
        parallel_action = torch.clamp(parallel_action, max=1).long()
        sp_tile_actions = torch.clamp(sp_tile_actions * 10, 0, 15).long()
        
        return (order_action, tile_actions, parallel_action, sp_tile_actions)
        
    def forward(self, trg_seq: torch.Tensor, trg_mask: torch.Tensor,
                order_mask: torch.Tensor, tile_remain_budgets: torch.Tensor,
                tile_masks: torch.Tensor, parallel_mask: torch.Tensor,
                mode: int, cur_buffer_level: int, 
                trg_seq_disorder: torch.Tensor) -> Tuple:
        """
        前向传播 - 与Soter Actor完全相同的接口
        
        Args:
            与Soter Actor.forward()相同的参数
            
        Returns:
            Tuple: 与Soter Actor相同的输出格式
        """
        batch_size = trg_seq.shape[0]
        
        # 如果到达最后一层，直接返回
        if cur_buffer_level == len(self.buffer_size_list):
            order_action = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            log_probs = torch.zeros(batch_size, self.num_primes+1, device=self.device)
            log_prob_masks = torch.zeros(batch_size, self.num_primes+1, device=self.device)
            return (order_action, None, None, None, None), log_probs, log_prob_masks
            
        # 编码Soter状态
        state = self.encode_soter_state(
            trg_seq, trg_mask, order_mask, tile_remain_budgets,
            tile_masks, parallel_mask, mode, cur_buffer_level, trg_seq_disorder
        )
        
        # 通过diffusion policy生成动作
        with torch.no_grad():
            diffusion_action = self.diffusion_policy(state)
            
        # 解码为Soter动作格式
        actions = self.decode_diffusion_action(diffusion_action, batch_size, cur_buffer_level, mode)
        
        # 创建虚拟的log_probs和log_prob_masks（用于兼容性）
        log_probs = torch.zeros(batch_size, self.num_primes+1, device=self.device)
        log_prob_masks = torch.ones(batch_size, self.num_primes+1, device=self.device)
        
        return actions, log_probs, log_prob_masks


class EyerissRewardCalculator:
    """
    Eyeriss奖励计算器
    
    这个类复用Soter Eyeriss的Timeloop配置和奖励计算逻辑，
    为QGPO diffusion policy提供性能反馈。
    """
    
    def __init__(self, config: EasyDict):
        self.config = config
        self.device = config.device
        
        # Eyeriss配置路径
        self.eyeriss_config_dir = '/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config'
        self.timeloop_config_path = f'./tmp/eyeriss_out_config_{datetime.now().strftime("%H:%M:%S")}'
        
        # 初始化TimeloopEnv
        self.timeloop_env = TimeloopEnv(
            config_path=self.timeloop_config_path,
            in_config_dir=self.eyeriss_config_dir,
            arch_file='eyeriss',
            debug=config.get('debug', False),
            use_sparse=config.get('use_sparse', True),
            density=config.get('density', None)
        )
        
        # 获取Eyeriss架构信息
        self.num_buf_levels = self.timeloop_env.get_num_buffer_levels()
        self.buffer_size_list = self.timeloop_env.get_buffer_size_list()
        self.buf_spmap_cstr = self.timeloop_env.get_buffer_spmap_cstr()
        self.buffers_with_spmap = list(self.timeloop_env.get_buffers_with_spmap())
        self.dimension, self.dimension_prime, self.prime2idx = self.timeloop_env.get_dimension_primes()
        self.num_primes = len(self.prime2idx.keys())
        
        # 创建Soter配置
        self.soter_config = {
            'prime2idx': self.prime2idx,
            'buffer_size_list': self.buffer_size_list,
            'buf_spmap_cstr': self.buf_spmap_cstr,
            'steps_per_level': 7,  # Eyeriss使用7个步骤
            'problem_instance': self._get_default_problem_instance()
        }
        
        # 创建diffusion bridge
        self.diffusion_bridge = EyerissDiffusionBridge(config, self.soter_config)
        
        print(f"Eyeriss架构信息:")
        print(f"  缓冲区级别数: {self.num_buf_levels}")
        print(f"  缓冲区大小: {self.buffer_size_list}")
        print(f"  空间映射约束: {self.buf_spmap_cstr}")
        print(f"  质数映射: {self.prime2idx}")
        
    def _get_default_problem_instance(self) -> Dict[str, Any]:
        """获取默认问题实例"""
        return {
            'Wstride': 1,
            'Hstride': 1,
            'Wdilation': 1,
            'Hdilation': 1
        }
        
    def run_timeloop_simulation(self, mapping_solution: Dict[str, Any], 
                               problem_dims: Dict[str, int]) -> Dict[str, float]:
        """
        运行Timeloop模拟
        
        Args:
            mapping_solution: 映射解决方案
            problem_dims: 问题维度
            
        Returns:
            Dict[str, float]: 性能指标 (cycles, energy, edp等)
        """
        try:
            # 创建配置目录
            os.makedirs(self.timeloop_config_path, exist_ok=True)
            
            # 复制Eyeriss架构文件
            arch_src = os.path.join(self.eyeriss_config_dir, 'eyeriss.yaml')
            arch_dst = os.path.join(self.timeloop_config_path, 'arch.yaml')
            if os.path.exists(arch_src):
                shutil.copy2(arch_src, arch_dst)
            else:
                self._create_default_arch_config(arch_dst)
                
            # 复制mapspace文件
            mapspace_src = os.path.join(self.eyeriss_config_dir, 'mapspace.yaml')
            mapspace_dst = os.path.join(self.timeloop_config_path, 'mapspace.yaml')
            if os.path.exists(mapspace_src):
                shutil.copy2(mapspace_src, mapspace_dst)
            else:
                self._create_default_mapspace_config(mapspace_dst)
                
            # 创建问题配置
            problem_path = os.path.join(self.timeloop_config_path, 'problem.yaml')
            self._create_problem_config(problem_dims, problem_path)
            
            # 创建映射配置（如果需要）
            self._create_mapping_config(mapping_solution)
            
            # 运行Timeloop
            stats = self._run_timeloop_command()
            
            return stats
            
        except Exception as e:
            print(f"Timeloop模拟失败: {e}")
            return {'cycles': 1e9, 'energy': 1e9, 'edp': 1e18}
            
    def _create_default_arch_config(self, arch_path: str):
        """创建默认的Eyeriss架构配置"""
        arch_config = {
            'architecture': {
                'version': '0.3',
                'subtree': [
                    {
                        'name': 'DRAM',
                        'attributes': {
                            'type': 'DRAM',
                            'width': 64,
                            'block-size': 8,
                            'word-bits': 16
                        }
                    },
                    {
                        'name': 'GlobalBuffer',
                        'attributes': {
                            'type': 'SRAM',
                            'depth': 16384,
                            'width': 64,
                            'block-size': 8,
                            'word-bits': 16,
                            'read_bandwidth': 16,
                            'write_bandwidth': 16
                        }
                    },
                    {
                        'name': 'DummyBuffer',
                        'attributes': {
                            'type': 'SRAM',
                            'depth': 0,
                            'width': 16,
                            'block-size': 1,
                            'word-bits': 16
                        }
                    },
                    {
                        'name': 'InputRegFile',
                        'attributes': {
                            'type': 'regfile',
                            'depth': 12,
                            'width': 16,
                            'block-size': 1,
                            'word-bits': 16,
                            'cluster-size': 168
                        }
                    },
                    {
                        'name': 'WeightRegFile',
                        'attributes': {
                            'type': 'regfile',
                            'depth': 224,
                            'width': 16,
                            'block-size': 1,
                            'word-bits': 16,
                            'cluster-size': 168
                        }
                    },
                    {
                        'name': 'PsumRegFile',
                        'attributes': {
                            'type': 'regfile',
                            'depth': 16,
                            'width': 16,
                            'block-size': 1,
                            'word-bits': 24,
                            'cluster-size': 168
                        }
                    },
                    {
                        'name': 'mac',
                        'attributes': {
                            'type': 'intmac',
                            'word-bits': 16,
                            'instances': 168
                        }
                    }
                ]
            }
        }
        
        with open(arch_path, 'w') as f:
            yaml.dump(arch_config, f, default_flow_style=False)
            
    def _create_problem_config(self, problem_dims: Dict[str, int], problem_path: str):
        """创建问题配置文件"""
        
        # 基于Soter实际生成的问题配置格式
        problem_config = {
            'problem': {
                'instance': {
                    'C': problem_dims.get('C', 3),
                    'K': problem_dims.get('K', 64), 
                    'R': problem_dims.get('R', 3),
                    'S': problem_dims.get('S', 3),
                    'P': problem_dims.get('P', 224),
                    'Q': problem_dims.get('Q', 224),
                    'N': problem_dims.get('N', 1),
                    'Wstride': problem_dims.get('Wstride', 1),
                    'Hstride': problem_dims.get('Hstride', 1),
                    'Wdilation': problem_dims.get('Wdilation', 1),
                    'Hdilation': problem_dims.get('Hdilation', 1)
                },
                'shape': {
                    'name': 'CNN-Layer',
                    'dimensions': ['N', 'K', 'C', 'Y', 'X', 'R', 'S'],
                    'coefficients': [
                        {'name': 'Wstride', 'default': 1},
                        {'name': 'Hstride', 'default': 1},
                        {'name': 'Wdilation', 'default': 1},
                        {'name': 'Hdilation', 'default': 1}
                    ],
                    'data-spaces': [
                        {
                            'name': 'Weights',
                            'projection': [
                                [['C']],
                                [['K']],
                                [['R']],
                                [['S']]
                            ]
                        },
                        {
                            'name': 'Inputs', 
                            'projection': [
                                [['N']],
                                [['C']],
                                [['R', 'Wdilation'], ['P', 'Wstride']],
                                [['S', 'Hdilation'], ['Q', 'Hstride']]
                            ]
                        },
                        {
                            'name': 'Outputs',
                            'projection': [
                                [['N']],
                                [['K']],
                                [['Q']],
                                [['P']]
                            ],
                            'read-write': True
                        }
                    ]
                }
            }
        }
        
        with open(problem_path, 'w') as f:
            yaml.dump(problem_config, f, default_flow_style=False)
            
    def _create_default_mapspace_config(self, mapspace_path: str):
        """创建默认的mapspace配置"""
        mapspace_config = {
            'mapspace': {
                'constraints': [
                    {
                        'target': 'PsumRegFile',
                        'type': 'datatype',
                        'keep': ['Outputs'],
                        'bypass': ['Weights', 'Inputs']
                    },
                    {
                        'target': 'WeightRegFile',
                        'type': 'datatype',
                        'keep': ['Weights'],
                        'bypass': ['Inputs', 'Outputs']
                    },
                    {
                        'target': 'InputRegFile',
                        'type': 'datatype',
                        'keep': ['Inputs'],
                        'bypass': ['Weights', 'Outputs']
                    },
                    {
                        'target': 'DummyBuffer',
                        'type': 'datatype',
                        'bypass': ['Inputs', 'Weights', 'Outputs']
                    },
                    {
                        'target': 'GlobalBuffer',
                        'type': 'datatype',
                        'keep': ['Inputs', 'Outputs'],
                        'bypass': ['Weights']
                    },
                    {
                        'target': 'DRAM',
                        'type': 'datatype',
                        'keep': ['Inputs', 'Outputs', 'Weights']
                    }
                ]
            }
        }
        
        with open(mapspace_path, 'w') as f:
            yaml.dump(mapspace_config, f, default_flow_style=False)
            
    def _create_mapping_config(self, mapping_solution: Dict[str, Any]):
        """创建映射配置文件"""
        if not mapping_solution:
            return
            
        mapping_path = os.path.join(self.timeloop_config_path, 'mapping.yaml')
        mapping_config = {
            'mapping': mapping_solution
        }
        
        with open(mapping_path, 'w') as f:
            yaml.dump(mapping_config, f, default_flow_style=False)
            

            
    def _run_timeloop_command(self) -> Dict[str, float]:
        """运行Timeloop命令并解析结果"""
        try:
            # 设置环境变量
            env = os.environ.copy()
            env['PATH'] = '/root/Soter_v4/Soter_v4/timeloop-v2.0/bin:' + env.get('PATH', '')
            env['LD_LIBRARY_PATH'] = '/root/Soter_v4/Soter_v4/timeloop-v2.0/lib:' + env.get('LD_LIBRARY_PATH', '')
            
            # 构建命令
            cmd = [
                'timeloop-model',
                os.path.join(self.timeloop_config_path, 'arch.yaml'),
                os.path.join(self.timeloop_config_path, 'problem.yaml'),
                os.path.join(self.timeloop_config_path, 'mapspace.yaml')
            ]
            
            # 使用Popen运行命令，与Soter代码保持一致
            from subprocess import Popen, PIPE
            process = Popen(cmd, stdout=PIPE, stderr=PIPE, cwd=self.timeloop_config_path, env=env)
            stdout, stderr = process.communicate()
            process.wait()
            
            if stderr:
                print(f"Timeloop命令失败: {stderr.decode()}")
                return {'cycles': 1e9, 'energy': 1e9, 'edp': 1e18}
                
            # 解析统计文件
            return self._parse_timeloop_stats()
            
        except Exception as e:
            print(f"运行Timeloop命令时出错: {e}")
            return {'cycles': 1e9, 'energy': 1e9, 'edp': 1e18}
            
    def _parse_timeloop_stats(self) -> Dict[str, float]:
        """解析Timeloop统计文件"""
        stats_file = os.path.join(self.timeloop_config_path, 'timeloop-model.stats.txt')
        
        stats = {'cycles': 1e9, 'energy': 1e9, 'edp': 1e18}
        
        if not os.path.exists(stats_file):
            print(f"统计文件不存在: {stats_file}")
            return stats
            
        try:
            with open(stats_file, 'r') as f:
                lines = f.readlines()
                
            # 按照Soter代码中run_config.py的解析方式
            import re
            for line in lines:
                # 解析energy
                energy_match = re.match(r"Energy: (.*) uJ", line)
                if energy_match:
                    stats['energy'] = float(energy_match.group(1))
                else:
                    # 解析cycles
                    cycles_match = re.match(r"Cycles: (.*)", line)
                    if cycles_match:
                        stats['cycles'] = int(cycles_match.group(1))
                        
            # 计算EDP
            stats['edp'] = stats['cycles'] * stats['energy']
            
        except Exception as e:
            print(f"解析统计文件时出错: {e}")
            
        return stats
        
    def calculate_reward(self, stats: Dict[str, float], 
                        target_metrics: Optional[Dict[str, float]] = None) -> float:
        """
        计算奖励值
        
        Args:
            stats: Timeloop统计结果
            target_metrics: 目标指标（可选）
            
        Returns:
            float: 奖励值
        """
        # 基础奖励：EDP的倒数
        base_reward = 1.0 / (stats['edp'] + 1e-6)
        
        # 归一化奖励
        normalized_reward = np.log10(base_reward + 1e-10)
        
        # 添加约束惩罚
        penalty = 0.0
        if stats['cycles'] > 1e8:  # 周期数过大
            penalty += 1.0
        if stats['energy'] > 1e8:  # 能量过大
            penalty += 1.0
            
        final_reward = normalized_reward - penalty
        
        return final_reward
        
    def evaluate_batch(self, states: torch.Tensor, 
                      problem_dims_list: List[Dict[str, int]]) -> torch.Tensor:
        """
        批量评估状态
        
        Args:
            states: 状态批次 [batch_size, state_dim]
            problem_dims_list: 问题维度列表
            
        Returns:
            torch.Tensor: 奖励批次 [batch_size]
        """
        batch_size = states.shape[0]
        rewards = torch.zeros(batch_size, device=self.device)
        
        for i in range(batch_size):
            try:
                # 从状态生成映射解决方案（简化版）
                mapping_solution = self._state_to_mapping(states[i])
                
                # 运行Timeloop模拟
                stats = self.run_timeloop_simulation(
                    mapping_solution, 
                    problem_dims_list[i] if i < len(problem_dims_list) else problem_dims_list[0]
                )
                
                # 计算奖励
                reward = self.calculate_reward(stats)
                rewards[i] = reward
                
            except Exception as e:
                print(f"评估第{i}个样本时出错: {e}")
                rewards[i] = -10.0  # 惩罚值
                
        return rewards
        
    def _state_to_mapping(self, state: torch.Tensor) -> Dict[str, Any]:
        """
        从状态生成映射解决方案（简化版）
        
        Args:
            state: 单个状态 [state_dim]
            
        Returns:
            Dict[str, Any]: 映射解决方案
        """
        # 这里应该实现从状态到映射的转换逻辑
        # 为简化，返回默认映射
        return {
            'temporal_factors': {},
            'spatial_factors': {},
            'permutations': {}
        }


if __name__ == "__main__":
    # 测试代码
    config = EasyDict({
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'hidden_dim': 256,
        'num_layers': 4,
        'debug': True
    })
    
    # 创建奖励计算器
    reward_calculator = EyerissRewardCalculator(config)
    
    # 测试Timeloop模拟
    problem_dims = {'N': 1, 'K': 64, 'C': 64, 'P': 56, 'Q': 56, 'R': 3, 'S': 3}
    mapping_solution = {}
    
    stats = reward_calculator.run_timeloop_simulation(mapping_solution, problem_dims)
    reward = reward_calculator.calculate_reward(stats)
    
    print(f"测试结果:")
    print(f"  统计: {stats}")
    print(f"  奖励: {reward}")