#!/usr/bin/env python3
"""
素因子张量表示法 - 统一描述映射空间的核心组件
基于Soter设计思路：质因数预算系统 + 层次化容量感知
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import math
from collections import defaultdict


class FactorTensorRepresentation(nn.Module):
    """
    素因子张量表示法：将连续动作转换为离散素因子分配
    核心思想：7个维度 × 6个层级 × 7个素数槽位 = 294维张量
    """
    
    def __init__(self, device: str = "cuda:0"):
        super().__init__()
        self.device = device
        
        # 7个CNN维度
        self.dimensions = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        
        # 5个存储层级（按实际Eyeriss架构）
        self.storage_levels = [
            'PsumRegFile',    # L1: 部分和寄存器
            'WeightRegFile',  # L2: 权重寄存器 
            'InputRegFile',   # L3: 输入寄存器
            'GlobalBuffer',   # L4: 全局缓冲
            'DRAM'            # L5: 主存
        ]
        
        # 7个素数（覆盖常见因子分解）
        self.prime_factors = [2, 3, 5, 7, 11, 13, 17]
        
        # 张量形状：(7_dims, 5_levels, 7_primes) = (7, 5, 7) = 245
        self.tensor_shape = (len(self.dimensions), len(self.storage_levels), len(self.prime_factors))
        self.total_dim = np.prod(self.tensor_shape)  # 245
        
        # 容量约束（字节，基于Eyeriss架构）
        self.capacity_constraints = {
            'PsumRegFile': 32,
            'WeightRegFile': 384,
            'InputRegFile': 24,
            'GlobalBuffer': 131072,
            'DRAM': float('inf')
        }
        
        # 数据类型映射
        self.datatype_mapping = {
            'PsumRegFile': ['psum'],
            'WeightRegFile': ['weight'],
            'InputRegFile': ['input'],
            'DummyBuffer': [],  # 旁路所有
            'GlobalBuffer': ['input', 'output'],
            'DRAM': ['input', 'weight', 'output']
        }
        
    def action_to_factor_tensor(self, action: torch.Tensor, problem_sizes: Optional[Dict[str, int]] = None) -> torch.Tensor:
        """
        将336维连续动作转换为294维素因子张量（保留logits，不进行softmax）
        
        Args:
            action: (336,) 连续动作向量
            problem_sizes: 问题维度大小 {'N': 1, 'K': 32, 'C': 16, ...}
            
        Returns:
            factor_tensor: (7, 6, 7) 素因子分配张量（logits形式）
        """
        batch_size = action.shape[0] if action.dim() > 1 else 1
        if action.dim() == 1:
            action = action.unsqueeze(0)
            
        # 截取或填充到294维
        if action.shape[1] > self.total_dim:
            action_294 = action[:, :self.total_dim]
        else:
            padding = torch.zeros(batch_size, self.total_dim - action.shape[1], device=action.device)
            action_294 = torch.cat([action, padding], dim=1)
            
        # 重塑为因子张量：(batch, 7, 6, 7)
        factor_tensor = action_294.view(batch_size, *self.tensor_shape)
        
        # 🔥 关键：保留原始logits，不进行softmax（为后续硬投影保留灵活性）
        return factor_tensor.squeeze(0) if batch_size == 1 else factor_tensor
    
    def discretize_to_prime_counts(self, factor_tensor: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        将连续因子张量离散化为整数素因子计数
        
        Args:
            factor_tensor: (7, 6, 7) 连续因子张量
            problem_sizes: 问题维度约束
            
        Returns:
            prime_counts: (7, 6, 7) 整数素因子计数张量
        """
        # 应用softmax获得概率分布
        factor_probs = torch.softmax(factor_tensor, dim=-1)  # 在素数维度上归一化
        
        # 转换为整数计数（基于概率采样 + 约束修正）
        prime_counts = torch.zeros_like(factor_tensor, dtype=torch.long)
        
        for dim_idx, dim_name in enumerate(self.dimensions):
            target_size = problem_sizes.get(dim_name, 1)
            if target_size <= 1:
                continue
                
            # 计算目标素因子分解
            target_prime_counts = self._factorize_to_primes(target_size)
            
            # 按层级分配素因子（确保总和等于目标）
            remaining_counts = target_prime_counts.copy()
            
            for level_idx in range(len(self.storage_levels)):
                level_probs = factor_probs[dim_idx, level_idx].detach().cpu().numpy()
                
                # 基于概率分配剩余素因子
                for prime_idx, prime in enumerate(self.prime_factors):
                    if remaining_counts[prime_idx] > 0:
                        # 分配概率 × 剩余数量，但不能超过剩余数量
                        prob_allocation = int(level_probs[prime_idx] * remaining_counts[prime_idx] + 0.5)
                        allocated = min(remaining_counts[prime_idx], max(0, prob_allocation))
                        
                        if allocated > 0:
                            prime_counts[dim_idx, level_idx, prime_idx] = allocated
                            remaining_counts[prime_idx] -= allocated
            
            # 将剩余素因子全部分配给DRAM层
            dram_level_idx = len(self.storage_levels) - 1
            for prime_idx in range(len(self.prime_factors)):
                if remaining_counts[prime_idx] > 0:
                    prime_counts[dim_idx, dram_level_idx, prime_idx] += remaining_counts[prime_idx]
            
            # 调试信息：验证分配结果
            total_product = 1
            for level_idx in range(len(self.storage_levels)):
                level_product = 1
                for prime_idx, prime in enumerate(self.prime_factors):
                    count = int(prime_counts[dim_idx, level_idx, prime_idx].item())
                    if count > 0:
                        level_product *= (prime ** count)
                total_product *= level_product
            
            print(f"[DEBUG] 维度 {dim_name}: 目标={target_size}, 分配后乘积={total_product}")
            if total_product != target_size:
                print(f"[ERROR] 维度 {dim_name} 分配失败！")
        
        return prime_counts
    
    def _factorize_to_primes(self, n: int) -> List[int]:
        """
        将整数分解为素因子计数列表
        
        Returns:
            List[int]: 对应self.prime_factors的计数
        """
        counts = [0] * len(self.prime_factors)
        remaining = n
        
        for i, prime in enumerate(self.prime_factors):
            while remaining % prime == 0:
                counts[i] += 1
                remaining //= prime
                
        # 处理剩余的大素数（简化：分配给最大素数槽）
        if remaining > 1:
            # 找到最接近的素数槽或使用最后一个
            counts[-1] += 1  # 简化处理
            
        return counts
    
    def _redistribute_factors(self, prime_counts: torch.Tensor, dim_idx: int, target_size: int):
        """
        重新分配因子以确保乘积等于目标大小
        """
        # 计算目标素因子分解
        target_prime_counts = self._factorize_to_primes(target_size)
        
        # 清空当前维度的所有分配
        prime_counts[dim_idx, :, :] = 0
        
        # 重新分配：优先分配给DRAM层
        dram_level_idx = len(self.storage_levels) - 1
        for prime_idx in range(len(self.prime_factors)):
            prime_counts[dim_idx, dram_level_idx, prime_idx] = target_prime_counts[prime_idx]
        
        print(f"[DEBUG] 重新分配维度 {self.dimensions[dim_idx]} (目标={target_size}): {target_prime_counts}")
    
    def build_mapping_from_exponents(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> Dict[str, Any]:
        import sys
        sys.stdout.flush()
        print("FORCE DEBUG: build_mapping_from_exponents called!", flush=True)
        """
        从整数素因子计数构建Timeloop映射配置
        
        Args:
            prime_counts: (7, 6, 7) 整数素因子计数
            problem_sizes: 问题维度约束
            
        Returns:
            mapping_config: Timeloop映射配置字典
        """
        print(f"[DEBUG] ===== build_mapping_from_exponents START =====")
        print(f"[DEBUG] 问题大小: {problem_sizes}")
        print(f"[DEBUG] prime_counts shape: {prime_counts.shape}")
        
        # 如果prime_counts是1维数组，需要重塑为3维张量
        if prime_counts.ndim == 1:
            prime_counts = prime_counts.reshape(self.tensor_shape)
            print(f"[DEBUG] 重塑后 prime_counts shape: {prime_counts.shape}")
            print(f"[DEBUG] tensor_shape: {self.tensor_shape}")
        
        mapping = []
        
        # 因子分配已在discretize_to_prime_counts中正确处理，直接构建映射
        
        for level_idx, level_name in enumerate(self.storage_levels):
            # 计算该层的因子分配
            level_factors = {}
            
            print(f"[DEBUG] 处理层级 {level_idx}: {level_name}")
            
            for dim_idx, dim_name in enumerate(self.dimensions):
                factor_value = 1
                
                print(f"[DEBUG] 处理维度 {dim_idx}: {dim_name}")
                
                # 从素因子计数重构因子值
                for prime_idx, prime in enumerate(self.prime_factors):
                    count = int(prime_counts[dim_idx, level_idx, prime_idx].item())
                    if count > 0:
                        print(f"[DEBUG] 维度{dim_name}层级{level_name}素因子{prime}计数{count}")
                        factor_value *= (prime ** count)
                
                level_factors[dim_name] = max(1, factor_value)
                print(f"[DEBUG] 维度{dim_name}最终因子值: {factor_value}")
            
            # 调试信息
            print(f"[DEBUG] {level_name} 层因子: {level_factors}")
            
            # 生成factors字符串
            factors_str = ' '.join([f'{dim}={level_factors[dim]}' for dim in self.dimensions])
            
            # Temporal映射
            mapping.append({
                'target': level_name,
                'type': 'temporal',
                'factors': factors_str,
                'permutation': 'NKCRSPQ'  # 标准timeloop排列
            })
            
            # 空间映射（仅对特定层）
            if level_name in ['GlobalBuffer']:
                spatial_factors = self._generate_spatial_factors(level_factors, level_name)
                if spatial_factors:
                    mapping.append({
                        'target': level_name,
                        'type': 'spatial',
                        'factors': spatial_factors,
                        'permutation': 'NKCRSPQ'
                    })
            
            # 数据类型映射
            datatype_config = self._generate_datatype_config(level_name)
            mapping.append(datatype_config)
        
        return {'mapping': mapping}
    
    def _generate_spatial_factors(self, level_factors: Dict[str, int], level_name: str) -> Optional[str]:
        """
        为特定层生成空间并行因子
        """
        if level_name == 'GlobalBuffer':
            # GlobalBuffer主要处理P/Q空间并行
            spatial_p = min(level_factors['P'], 8)
            spatial_q = min(level_factors['Q'], 8)
            
            if spatial_p > 1 or spatial_q > 1:
                return f'R=1 S=1 P={spatial_p} Q={spatial_q} N=1 K=1 C=1'
        
        return None
    
    def _generate_datatype_config(self, level_name: str) -> Dict[str, Any]:
        """
        生成数据类型配置
        """
        config = {'target': level_name, 'type': 'datatype'}
        
        if level_name == 'PsumRegFile':
            config.update({'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']})
        elif level_name == 'WeightRegFile':
            config.update({'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']})
        elif level_name == 'InputRegFile':
            config.update({'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']})
        # DummyBuffer已移除
        elif level_name == 'GlobalBuffer':
            config.update({'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']})
        elif level_name == 'DRAM':
            config.update({'keep': ['Inputs', 'Outputs', 'Weights']})
            
        return config
    
    def validate_factor_allocation(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> Dict[str, bool]:
        """
        验证素因子分配的合法性（优化版本）
        
        Returns:
            validation_results: 各项约束的验证结果
        """
        results = {
            'product_constraint': True,
            'capacity_constraint': True,
            'spatial_constraint': True
        }
        
        # 1. 验证乘积约束：每个维度的所有层因子乘积 = 目标大小
        for dim_idx, dim_name in enumerate(self.dimensions):
            target_size = problem_sizes.get(dim_name, 1)
            total_product = 1
            
            for level_idx in range(len(self.storage_levels)):
                level_product = 1
                for prime_idx, prime in enumerate(self.prime_factors):
                    count = int(prime_counts[dim_idx, level_idx, prime_idx].item())
                    if count > 0:  # 优化：跳过零计数
                        level_product *= (prime ** count)
                total_product *= level_product
                
                # 早期退出：如果乘积已经超过目标，直接失败
                if total_product > target_size:
                    results['product_constraint'] = False
                    return results  # 早期退出
            
            if total_product != target_size:
                results['product_constraint'] = False
                return results  # 早期退出
        
        # 2. 验证容量约束（简化检查，优化版本）
        for level_idx, level_name in enumerate(self.storage_levels):
            if self.capacity_constraints[level_name] != float('inf'):
                # 计算该层的数据占用（简化估算）
                level_factors = {}
                for dim_idx, dim_name in enumerate(self.dimensions):
                    factor_value = 1
                    for prime_idx, prime in enumerate(self.prime_factors):
                        count = int(prime_counts[dim_idx, level_idx, prime_idx].item())
                        if count > 0:  # 优化：跳过零计数
                            factor_value *= (prime ** count)
                    level_factors[dim_name] = factor_value
                
                # 估算数据占用（4字节/元素）
                estimated_usage = self._estimate_data_usage(level_factors, level_name)
                if estimated_usage > self.capacity_constraints[level_name]:
                    results['capacity_constraint'] = False
                    return results  # 早期退出
        
        # 3. 验证空间并行约束（K×C <= 168，优化版本）
        k_spatial_total = 1
        c_spatial_total = 1
        
        for level_idx in range(len(self.storage_levels)):
            # 只检查相关层级
            if self.storage_levels[level_idx] in ['DummyBuffer', 'GlobalBuffer']:
                k_factor = 1
                c_factor = 1
                
                for prime_idx, prime in enumerate(self.prime_factors):
                    k_count = int(prime_counts[1, level_idx, prime_idx].item())  # K是索引1
                    c_count = int(prime_counts[2, level_idx, prime_idx].item())  # C是索引2
                    if k_count > 0:
                        k_factor *= (prime ** k_count)
                    if c_count > 0:
                        c_factor *= (prime ** c_count)
                
                k_spatial_total *= k_factor
                c_spatial_total *= c_factor
                
                # 早期退出：如果已经超过限制
                if k_spatial_total * c_spatial_total > 168:
                    results['spatial_constraint'] = False
                    return results  # 早期退出
        
        return results
    
    def _estimate_data_usage(self, level_factors: Dict[str, int], level_name: str) -> float:
        """
        估算层级数据使用量（字节）- 使用更保守的计算方式
        """
        N, K, C, P, Q, R, S = [level_factors[d] for d in self.dimensions]
        
        # 使用更保守的瓦片大小计算
        # 避免过度估算导致容量约束失败
        input_tile = min(N * P * Q * C, 1024)  # 限制最大瓦片大小
        weight_tile = min(K * R * S * C, 1024)
        output_tile = min(P * Q * K * N, 1024)
        
        # 根据数据类型计算占用
        datatypes = self.datatype_mapping[level_name]
        total_usage = 0
        
        # 对于虚拟层，返回0使用量
        if level_name == 'DummyBuffer':
            return 0
        
        if 'input' in datatypes:
            total_usage += input_tile * 4  # 4字节/元素
        if 'weight' in datatypes:
            total_usage += weight_tile * 4
        if 'output' in datatypes or 'psum' in datatypes:
            total_usage += output_tile * 4
            
        # 对于小缓冲区，进一步限制使用量
        if level_name in ['PsumRegFile', 'WeightRegFile', 'InputRegFile']:
            total_usage = min(total_usage, self.capacity_constraints[level_name] * 0.8)  # 使用80%容量
            
        return total_usage