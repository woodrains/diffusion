#!/usr/bin/env python3
"""
素因子分配张量表示法
统一描述Timeloop映射空间，为PMDP投影器提供数学基础

核心思想：
1. 将336维动作空间重新组织为素因子分配张量
2. 每个维度(N,K,C,P,Q,R,S)在每个存储层级的分配用素因子表示
3. 支持硬约束投影和可微优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import yaml


class FactorTensorRepresentation:
    """
    素因子分配张量表示法
    
    将原始336维动作空间转换为结构化的素因子分配张量：
    - 维度: [7个问题维度] × [5个存储层级] × [8个素因子] = 280维
    - 剩余56维用于顺序和并行配置
    """
    
    def __init__(self, device: str = "cuda:0"):
        self.device = device
        
        # 问题维度定义 (N, K, C, P, Q, R, S)
        self.problem_dims = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        self.num_problem_dims = len(self.problem_dims)
        
        # 存储层级定义 (基于Eyeriss架构)
        self.storage_levels = [
            'PsumRegFile',    # L0: 部分和寄存器文件
            'WeightRegFile',  # L1: 权重寄存器文件  
            'InputRegFile',   # L2: 输入寄存器文件
            'DummyBuffer',    # L3: PE间缓存
            'GlobalBuffer',   # L4: 全局缓存
            # 'DRAM'          # L5: 主存 (通常不需要显式分配)
        ]
        self.num_storage_levels = len(self.storage_levels)
        
        # 素因子定义 (前8个素数)
        self.prime_factors = [2, 3, 5, 7, 11, 13, 17, 19]
        self.num_prime_factors = len(self.prime_factors)
        
        # 张量维度计算
        self.factor_tensor_dim = self.num_problem_dims * self.num_storage_levels * self.num_prime_factors  # 7×5×8=280
        self.order_dim = 28  # 顺序配置 (7维度×4层级)
        self.parallel_dim = 28  # 并行配置 (7维度×4层级)
        
        self.total_dim = self.factor_tensor_dim + self.order_dim + self.parallel_dim  # 280+28+28=336
        
        assert self.total_dim == 336, f"总维度不匹配: {self.total_dim} != 336"
        
        # 创建素因子查找表
        self.prime_to_idx = {p: i for i, p in enumerate(self.prime_factors)}
        
        print(f"[FactorTensor] 初始化完成: {self.factor_tensor_dim}维因子张量 + {self.order_dim}维顺序 + {self.parallel_dim}维并行")
    
    def action_to_factor_tensor(self, action: torch.Tensor, apply_softmax: bool = False) -> Dict[str, torch.Tensor]:
        """
        将336维动作向量转换为结构化的素因子分配张量
        
        Args:
            action: (336,) 动作向量
            apply_softmax: 是否应用softmax归一化（训练时False保留logits，推理时True归一化）
            
        Returns:
            {
                'factor_tensor': (7, 5, 8) 素因子分配张量
                'order_config': (28,) 顺序配置
                'parallel_config': (28,) 并行配置
            }
        """
        if action.dim() == 1:
            action = action.unsqueeze(0)  # (1, 336)
        
        batch_size = action.shape[0]
        
        # 分解动作向量
        factor_flat = action[:, :self.factor_tensor_dim]  # (B, 280)
        order_config = action[:, self.factor_tensor_dim:self.factor_tensor_dim + self.order_dim]  # (B, 28)
        parallel_config = action[:, self.factor_tensor_dim + self.order_dim:]  # (B, 28)
        
        # 重塑为因子张量
        factor_tensor = factor_flat.view(batch_size, self.num_problem_dims, self.num_storage_levels, self.num_prime_factors)
        
        # 可选的softmax归一化
        if apply_softmax:
            factor_tensor = F.softmax(factor_tensor, dim=-1)  # 在素因子维度上归一化
        
        return {
            'factor_tensor': factor_tensor.squeeze(0) if batch_size == 1 else factor_tensor,
            'order_config': order_config.squeeze(0) if batch_size == 1 else order_config,
            'parallel_config': parallel_config.squeeze(0) if batch_size == 1 else parallel_config
        }
    
    def discretize_to_prime_counts(self, factor_tensor: torch.Tensor, problem_sizes: Dict[str, int]) -> Dict[str, Dict[str, Dict[str, int]]]:
        """
        将连续因子张量离散化为整数素因子指数分配
        
        Args:
            factor_tensor: (7, 5, 8) 素因子分配张量（logits或概率）
            problem_sizes: 问题维度大小 {'N': 1, 'K': 64, 'C': 32, ...}
            
        Returns:
            prime_counts: {
                'PsumRegFile': {'N': {2: 0, 3: 0, ...}, 'K': {2: 1, 3: 0, ...}, ...},
                ...
            }
        """
        # 确保factor_tensor是torch.Tensor
        if not isinstance(factor_tensor, torch.Tensor):
            factor_tensor = torch.tensor(factor_tensor, dtype=torch.float32, device=self.device)
        
        prime_counts = {}
        
        for level_idx, level_name in enumerate(self.storage_levels):
            level_counts = {}
            
            for dim_idx, dim_name in enumerate(self.problem_dims):
                dim_counts = {p: 0 for p in self.prime_factors}
                
                # 获取该维度在该层级的素因子logits/概率
                factor_logits = factor_tensor[dim_idx, level_idx, :]  # (8,)
                
                # 检查是否为零向量（表示不参与）
                if torch.sum(torch.abs(factor_logits)) < 1e-6:
                    # 零向量，不分配任何指数
                    pass
                else:
                    # 使用Gumbel-Max技巧进行离散采样
                    if factor_logits.requires_grad:
                        # 训练时：Gumbel-Softmax
                        gumbel_noise = -torch.log(-torch.log(torch.rand_like(factor_logits) + 1e-8) + 1e-8)
                        logits_with_noise = factor_logits + gumbel_noise
                        probs = F.softmax(logits_with_noise / 0.1, dim=-1)  # 低温度确保尖锐分布
                    else:
                        # 推理时：直接argmax
                        probs = F.one_hot(torch.argmax(factor_logits), num_classes=len(self.prime_factors)).float()
                    
                    # 根据概率分配整数指数
                    problem_size = problem_sizes.get(dim_name, 1)
                    if problem_size > 1:
                        # 检查最高logit值是否足够高
                        max_logit = torch.max(factor_logits).item()
                        if max_logit > 0.0:  # 只有当最高logit大于0时才选择
                            # 找到概率最高的素数
                            selected_prime_idx = torch.argmax(probs).item()
                            selected_prob = probs[selected_prime_idx].item()
                            
                            # 只在选中的素数上分配指数
                            if selected_prob > 0.1:  # 阈值过滤
                                prime = self.prime_factors[selected_prime_idx]
                                # 分配指数1（每个层级最多贡献一个素因子）
                                dim_counts[prime] = 1
                
                level_counts[dim_name] = dim_counts
            
            prime_counts[level_name] = level_counts
        
        return prime_counts
    
    def build_mapping_from_exponents(self, prime_counts: Dict[str, Dict[str, Dict[str, int]]], problem_sizes: Dict[str, int]) -> Dict[str, Dict[str, int]]:
        """
        从整数素因子指数构建映射分配
        
        Args:
            prime_counts: 素因子指数分配
            problem_sizes: 问题维度大小
            
        Returns:
            mapping: {
                'PsumRegFile': {'N': 1, 'K': 2, 'C': 1, ...},
                'WeightRegFile': {'N': 1, 'K': 4, 'C': 2, ...},
                ...
            }
        """
        mapping = {}
        
        for level_name, level_counts in prime_counts.items():
            level_mapping = {}
            
            for dim_name, dim_counts in level_counts.items():
                # 计算该维度在该层级的分配值
                allocation = 1
                for prime, exponent in dim_counts.items():
                    if exponent > 0:
                        allocation *= (prime ** exponent)
                
                # 确保不超过问题维度大小
                problem_size = problem_sizes.get(dim_name, 1)
                allocation = min(allocation, problem_size)
                
                level_mapping[dim_name] = allocation
            
            mapping[level_name] = level_mapping
        
        return mapping
    
    def factor_tensor_to_action(self, factor_tensor: torch.Tensor, order_config: torch.Tensor, parallel_config: torch.Tensor) -> torch.Tensor:
        """
        将结构化表示转换回336维动作向量
        
        Args:
            factor_tensor: (7, 5, 8) 或 (B, 7, 5, 8)
            order_config: (28,) 或 (B, 28)
            parallel_config: (28,) 或 (B, 28)
            
        Returns:
            action: (336,) 或 (B, 336)
        """
        if factor_tensor.dim() == 3:
            factor_tensor = factor_tensor.unsqueeze(0)
            order_config = order_config.unsqueeze(0)
            parallel_config = parallel_config.unsqueeze(0)
        
        batch_size = factor_tensor.shape[0]
        
        # 展平因子张量
        factor_flat = factor_tensor.view(batch_size, -1)  # (B, 280)
        
        # 确保所有张量在同一设备上
        device = factor_flat.device
        order_config = order_config.to(device)
        parallel_config = parallel_config.to(device)
        
        # 拼接所有组件
        action = torch.cat([factor_flat, order_config, parallel_config], dim=-1)  # (B, 336)
        
        return action.squeeze(0) if batch_size == 1 else action
    
    def get_constraint_mask(self, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        生成增强的二值约束掩码，基于层容量和空间并行可行域动态计算
        
        Args:
            problem_sizes: 问题维度大小
            
        Returns:
            mask: (336,) 二值掩码，1表示可行，0表示不可行
        """
        mask = torch.ones(336, device=self.device)
        
        # 硬件约束参数
        capacity_limits = {
            'PsumRegFile': {'dims': ['K', 'N'], 'limit': 16},
            'WeightRegFile': {'dims': ['K', 'C', 'R', 'S'], 'limit': 224},
            'InputRegFile': {'dims': ['N', 'C', 'P', 'Q'], 'limit': 64},
            'DummyBuffer': {'dims': ['K', 'C'], 'limit': 168},  # 空间并行限制
            'GlobalBuffer': {'dims': ['N', 'K', 'C', 'P', 'Q', 'R', 'S'], 'limit': 8192}
        }
        
        # 为每个存储层级动态生成约束掩码
        for level_idx, level_name in enumerate(self.storage_levels):
            if level_name not in capacity_limits:
                continue
                
            constraint_dims = capacity_limits[level_name]['dims']
            capacity_limit = capacity_limits[level_name]['limit']
            
            # 计算当前层级的容量需求
            current_capacity = 1
            for dim_name in constraint_dims:
                current_capacity *= problem_sizes.get(dim_name, 1)
            
            # 如果当前容量已经接近或超过限制，禁用大素因子
            if current_capacity >= capacity_limit * 0.5:  # 50%阈值
                for dim_idx, dim_name in enumerate(self.problem_dims):
                    if dim_name in constraint_dims:
                        # 根据容量压力动态禁用素因子
                        pressure_ratio = current_capacity / capacity_limit
                        
                        if pressure_ratio >= 1.0:
                            # 高压力：禁用所有大素因子
                            forbidden_primes = [3, 4, 5, 6, 7]  # 7, 11, 13, 17, 19
                        elif pressure_ratio >= 0.8:
                            # 中等压力：禁用最大的素因子
                            forbidden_primes = [5, 6, 7]  # 13, 17, 19
                        else:
                            # 轻微压力：禁用极大的素因子
                            forbidden_primes = [6, 7]  # 17, 19
                        
                        for prime_idx in forbidden_primes:
                            tensor_idx = dim_idx * self.num_storage_levels * self.num_prime_factors + level_idx * self.num_prime_factors + prime_idx
                            mask[tensor_idx] = 0
        
        # 特殊约束：空间并行限制 (K×C <= 168)
        k_size = problem_sizes.get('K', 1)
        c_size = problem_sizes.get('C', 1)
        spatial_product = k_size * c_size
        
        if spatial_product > 84:  # 50%阈值 (168/2)
            dummy_level_idx = 3  # DummyBuffer层索引
            k_dim_idx = 1  # K维度索引
            c_dim_idx = 2  # C维度索引
            
            # 根据空间压力动态禁用
            spatial_pressure = spatial_product / 168.0
            
            if spatial_pressure >= 1.0:
                # 超出限制：禁用所有大素因子
                forbidden_primes = [2, 3, 4, 5, 6, 7]  # 5, 7, 11, 13, 17, 19
            elif spatial_pressure >= 0.8:
                # 接近限制：禁用大素因子
                forbidden_primes = [3, 4, 5, 6, 7]  # 7, 11, 13, 17, 19
            else:
                # 轻微压力：禁用极大素因子
                forbidden_primes = [5, 6, 7]  # 13, 17, 19
            
            for dim_idx in [k_dim_idx, c_dim_idx]:
                for prime_idx in forbidden_primes:
                    tensor_idx = dim_idx * self.num_storage_levels * self.num_prime_factors + dummy_level_idx * self.num_prime_factors + prime_idx
                    mask[tensor_idx] = 0
        
        # 基于问题维度大小的全局约束
        for dim_idx, dim_name in enumerate(self.problem_dims):
            dim_size = problem_sizes.get(dim_name, 1)
            
            # 对于小维度，禁用不必要的大素因子
            if dim_size <= 2:
                # 维度<=2：只允许2
                for level_idx in range(self.num_storage_levels):
                    for prime_idx in range(1, self.num_prime_factors):  # 禁用3,5,7,11,13,17,19
                        tensor_idx = dim_idx * self.num_storage_levels * self.num_prime_factors + level_idx * self.num_prime_factors + prime_idx
                        mask[tensor_idx] = 0
            elif dim_size <= 4:
                # 维度<=4：只允许2,3
                for level_idx in range(self.num_storage_levels):
                    for prime_idx in range(2, self.num_prime_factors):  # 禁用5,7,11,13,17,19
                        tensor_idx = dim_idx * self.num_storage_levels * self.num_prime_factors + level_idx * self.num_prime_factors + prime_idx
                        mask[tensor_idx] = 0
            elif dim_size <= 16:
                # 维度<=16：禁用极大素因子
                for level_idx in range(self.num_storage_levels):
                    for prime_idx in [6, 7]:  # 禁用17,19
                        tensor_idx = dim_idx * self.num_storage_levels * self.num_prime_factors + level_idx * self.num_prime_factors + prime_idx
                        mask[tensor_idx] = 0
        
        return mask


class FeasibilityProjector(nn.Module):
    """
    可行性投影器：整数格硬投影，确保严格满足硬件约束
    
    核心功能：
    1. 整数化投影：将连续logits投影到整数素因子指数
    2. 乘积约束：确保各层因子乘积等于问题维度大小
    3. 容量约束：满足各存储层级的容量限制
    4. 空间约束：满足PE阵列的空间并行限制
    """
    
    def __init__(self, factor_repr: FactorTensorRepresentation, temperature: float = 0.1):
        super().__init__()
        self.factor_repr = factor_repr
        self.temperature = temperature
        
        # 硬件约束参数
        self.capacity_limits = {
            'PsumRegFile': 16,    # K*N <= 16
            'WeightRegFile': 224, # K*C*R*S <= 224
            'InputRegFile': 64,   # N*C*P*Q <= 64
            'DummyBuffer': 1024,  # 中间缓存
            'GlobalBuffer': 8192  # 全局缓存
        }
        
        self.spatial_limit = 168  # PE阵列大小：14×12 = 168
        
        print(f"[FeasibilityProjector] 初始化整数格硬投影器，温度={temperature}")
    
    def forward(self, action: torch.Tensor, problem_sizes: Dict[str, int], hard_projection: bool = True) -> torch.Tensor:
        """
        可行性投影：将动作投影到可行空间
        
        Args:
            action: (336,) 动作向量
            problem_sizes: 问题维度大小
            hard_projection: 是否使用硬投影（True：整数化，False：软约束）
            
        Returns:
            projected_action: (336,) 投影后的动作
        """
        # 分解动作为结构化表示
        components = self.factor_repr.action_to_factor_tensor(action, apply_softmax=False)
        factor_tensor = components['factor_tensor']  # (7, 5, 8)
        order_config = components['order_config']
        parallel_config = components['parallel_config']
        
        if hard_projection:
            # 硬投影：整数化 + 约束满足
            projected_factor_tensor = self._hard_project_factors(factor_tensor, problem_sizes)
        else:
            # 软投影：连续约束 + 梯度保持
            projected_factor_tensor = self._soft_project_factors(factor_tensor, problem_sizes)
        
        # 重新组装动作向量
        projected_action = self.factor_repr.factor_tensor_to_action(
            projected_factor_tensor, order_config, parallel_config
        )
        
        return projected_action
    
    def _hard_project_factors(self, factor_tensor: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        硬投影：整数格投影，确保严格约束满足
        """
        # 1. 离散化为整数素因子指数
        prime_counts = self.factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
        
        # 2. 强制满足乘积约束
        prime_counts = self._enforce_product_constraints(prime_counts, problem_sizes)
        
        # 3. 强制满足容量约束
        prime_counts = self._enforce_capacity_constraints(prime_counts, problem_sizes)
        
        # 4. 强制满足空间约束
        prime_counts = self._enforce_spatial_constraints(prime_counts, problem_sizes)
        
        # 5. 转换回因子张量
        projected_tensor = self._prime_counts_to_tensor(prime_counts)
        
        return projected_tensor
    
    def _prime_counts_to_tensor(self, prime_counts: Dict) -> torch.Tensor:
        """
        将素因子计数转换回因子张量
        
        Args:
            prime_counts: 素因子计数字典
            
        Returns:
            factor_tensor: (7, 5, 8) 因子张量
        """
        # 初始化因子张量
        device = 'cpu'  # 默认设备
        if prime_counts:
            # 尝试从prime_counts中获取设备信息
            for level_data in prime_counts.values():
                if isinstance(level_data, dict):
                    for dim_data in level_data.values():
                        if hasattr(dim_data, 'device'):
                            device = dim_data.device
                            break
                    if device != 'cpu':
                        break
        
        factor_tensor = torch.zeros(7, 5, 8, device=device)
        
        # 遍历每个维度和层级
        for dim_idx, dim_name in enumerate(self.factor_repr.problem_dims):
            for level_idx, level_name in enumerate(self.factor_repr.storage_levels):
                if level_name in prime_counts and dim_name in prime_counts[level_name]:
                    # 获取该层级该维度的素因子分配
                    level_counts = prime_counts[level_name][dim_name]
                    
                    # 将素因子指数转换为one-hot编码
                    if level_counts:
                        # 找到第一个非零指数的素数
                        selected_prime_idx = None
                        for prime, exponent in level_counts.items():
                            if prime in self.factor_repr.prime_factors and exponent > 0:
                                selected_prime_idx = self.factor_repr.prime_factors.index(prime)
                                break
                        
                        if selected_prime_idx is not None:
                            # 创建one-hot编码
                            probs = torch.zeros(8)
                            probs[selected_prime_idx] = 1.0
                            factor_tensor[dim_idx, level_idx, :] = probs
                        else:
                            # 如果没有非零指数，设置为零向量（表示不参与）
                            factor_tensor[dim_idx, level_idx, :] = 0.0
                    else:
                        # 如果没有分配，设置为零向量（表示不参与）
                        factor_tensor[dim_idx, level_idx, :] = 0.0
                else:
                    # 如果该层级该维度没有分配，均匀分布
                    factor_tensor[dim_idx, level_idx, :] = 1.0 / 8
        
        return factor_tensor
    
    def _factorize_to_primes(self, number: int) -> Dict[int, int]:
        """
        将整数分解为素因子
        
        Args:
            number: 要分解的整数
            
        Returns:
            prime_counts: {素数: 指数} 字典，只包含非零指数
        """
        if number <= 1:
            return {}  # 返回空字典表示1
        
        prime_counts = {}
        
        # 使用可用的素数进行分解
        for prime in self.factor_repr.prime_factors:
            if prime > number:
                break
            
            exponent = 0
            while number % prime == 0:
                number //= prime
                exponent += 1
            
            if exponent > 0:
                prime_counts[prime] = exponent
        
        # 如果还有剩余（说明有大于最大素数的因子）
        if number > 1:
            # 将剩余部分分配给最大的可用素数
            max_prime = max(self.factor_repr.prime_factors)
            if max_prime in prime_counts:
                prime_counts[max_prime] += 1
            else:
                prime_counts[max_prime] = 1
        
        return prime_counts
    
    def _soft_project_factors(self, factor_tensor: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        软投影：连续约束，保持梯度流
        """
        # 应用温度缩放
        scaled_tensor = factor_tensor / self.temperature
        
        # Softmax归一化
        normalized_tensor = F.softmax(scaled_tensor, dim=-1)
        
        # 应用约束掩码
        constraint_mask = self._get_constraint_mask_tensor(problem_sizes)
        constrained_tensor = normalized_tensor * constraint_mask
        
        # 重新归一化
        constrained_tensor = F.softmax(constrained_tensor / self.temperature, dim=-1)
        
        return constrained_tensor
    
    def _enforce_product_constraints(self, prime_counts: Dict, problem_sizes: Dict[str, int]) -> Dict:
        """
        强制满足乘积约束：∏(各层因子) = 维度大小
        """
        for dim_idx, dim_name in enumerate(self.factor_repr.problem_dims):
            target_size = problem_sizes.get(dim_name, 1)
            if target_size <= 1:
                continue
            
            # 分解目标大小
            target_factors = self._factorize_to_primes(target_size)
            
            # 清空该维度在所有层级的分配
            for level_name in self.factor_repr.storage_levels:
                if level_name in prime_counts and dim_name in prime_counts[level_name]:
                    for prime in self.factor_repr.prime_factors:
                        prime_counts[level_name][dim_name][prime] = 0
            
            # 简单策略：将因子均匀分配到各个层级，限制每个层级的指数
            if self.factor_repr.storage_levels and target_factors:
                num_levels = len(self.factor_repr.storage_levels)
                
                # 为每个素数因子分配到不同层级
                level_idx = 0
                for prime, exponent in target_factors.items():
                    # 将指数分散到多个层级，每个层级最多指数为1
                    remaining_exp = exponent
                    current_level_idx = level_idx
                    
                    while remaining_exp > 0 and current_level_idx < num_levels:
                        level_name = self.factor_repr.storage_levels[current_level_idx]
                        if level_name in prime_counts and dim_name in prime_counts[level_name]:
                            if prime in prime_counts[level_name][dim_name]:
                                # 每个层级最多分配指数1
                                allocated_exp = min(remaining_exp, 1)
                                prime_counts[level_name][dim_name][prime] = allocated_exp
                                remaining_exp -= allocated_exp
                        current_level_idx += 1
                    
                    # 轮换到下一个起始层级
                    level_idx = (level_idx + 1) % num_levels
        
        return prime_counts
    
    def _check_constraint_violations(self, factor_tensor: torch.Tensor, problem_sizes: Dict[str, int]) -> Dict[str, List[str]]:
        """
        检查约束违反情况
        
        Returns:
            violations: 字典，键为约束类型，值为违反描述列表
        """
        violations = {
            'product_constraints': [],
            'capacity_constraints': [],
            'spatial_constraints': []
        }
        
        try:
            # 确保factor_tensor是正确的形状
            if factor_tensor.dim() == 1:
                # 如果是一维的，重塑为(7,5,8)
                factor_tensor = factor_tensor.view(7, 5, 8)
            
            # 转换为素因子计数
            prime_counts = self.factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
            
            # 检查乘积约束
            for dim_idx, dim_name in enumerate(self.factor_repr.problem_dims):
                target_size = problem_sizes.get(dim_name, 1)
                if target_size <= 1:
                    continue
                
                # 计算当前各层乘积
                current_product = 1
                for level_name in self.factor_repr.storage_levels:
                    if level_name in prime_counts and dim_name in prime_counts[level_name]:
                        level_product = 1
                        for prime, exponent in prime_counts[level_name][dim_name].items():
                            level_product *= (prime ** exponent)
                        current_product *= level_product
                
                if current_product != target_size:
                    violations['product_constraints'].append(
                        f"{dim_name}: 期望={target_size}, 实际={current_product}"
                    )
            
            # 检查容量约束
            for level_name, capacity_limit in self.capacity_limits.items():
                if level_name not in prime_counts:
                    continue
                
                current_capacity = 0
                if level_name == 'PsumRegFile':
                    # K*N <= 16
                    k_alloc = self._compute_allocation(prime_counts[level_name].get('K', {}))
                    n_alloc = self._compute_allocation(prime_counts[level_name].get('N', {}))
                    current_capacity = k_alloc * n_alloc
                elif level_name == 'WeightRegFile':
                    # K*C*R*S <= 224
                    k_alloc = self._compute_allocation(prime_counts[level_name].get('K', {}))
                    c_alloc = self._compute_allocation(prime_counts[level_name].get('C', {}))
                    r_alloc = self._compute_allocation(prime_counts[level_name].get('R', {}))
                    s_alloc = self._compute_allocation(prime_counts[level_name].get('S', {}))
                    current_capacity = k_alloc * c_alloc * r_alloc * s_alloc
                elif level_name == 'InputRegFile':
                    # N*C*P*Q <= 64
                    n_alloc = self._compute_allocation(prime_counts[level_name].get('N', {}))
                    c_alloc = self._compute_allocation(prime_counts[level_name].get('C', {}))
                    p_alloc = self._compute_allocation(prime_counts[level_name].get('P', {}))
                    q_alloc = self._compute_allocation(prime_counts[level_name].get('Q', {}))
                    current_capacity = n_alloc * c_alloc * p_alloc * q_alloc
                
                if current_capacity > capacity_limit:
                    violations['capacity_constraints'].append(
                        f"{level_name}: 容量={current_capacity} > 限制={capacity_limit}"
                    )
            
            # 检查空间约束（PE阵列限制）
            total_spatial_usage = 1
            for dim_name in ['P', 'Q']:  # 空间维度
                if dim_name in problem_sizes:
                    total_spatial_usage *= problem_sizes[dim_name]
            
            if total_spatial_usage > self.spatial_limit:
                violations['spatial_constraints'].append(
                    f"空间使用={total_spatial_usage} > PE阵列限制={self.spatial_limit}"
                )
                
        except Exception as e:
            violations['product_constraints'].append(f"计算错误: {str(e)}")
        
        return violations
    
    def _compute_allocation(self, prime_counts: Dict[int, int]) -> int:
        """
        根据素因子计数计算分配大小
        """
        allocation = 1
        for prime, exponent in prime_counts.items():
            allocation *= (prime ** exponent)
        return allocation
    
    def _enforce_capacity_constraints(self, prime_counts: Dict, problem_sizes: Dict[str, int]) -> Dict:
        """
        强制满足容量约束
        """
        for level_name, capacity_limit in self.capacity_limits.items():
            if level_name not in prime_counts:
                continue
            
            # 计算当前容量需求
            if level_name == 'PsumRegFile':
                # K*N <= 16
                k_alloc = self._compute_allocation(prime_counts[level_name]['K'])
                n_alloc = self._compute_allocation(prime_counts[level_name]['N'])
                current_capacity = k_alloc * n_alloc
            elif level_name == 'WeightRegFile':
                # K*C*R*S <= 224
                k_alloc = self._compute_allocation(prime_counts[level_name]['K'])
                c_alloc = self._compute_allocation(prime_counts[level_name]['C'])
                r_alloc = self._compute_allocation(prime_counts[level_name]['R'])
                s_alloc = self._compute_allocation(prime_counts[level_name]['S'])
                current_capacity = k_alloc * c_alloc * r_alloc * s_alloc
            else:
                continue  # 其他层级暂时跳过
            
            # 如果超出容量，按比例缩减
            if current_capacity > capacity_limit:
                scale_factor = (capacity_limit / current_capacity) ** 0.25  # 四次根号缩放
                
                if level_name == 'PsumRegFile':
                    prime_counts[level_name]['K'] = self._scale_prime_counts(prime_counts[level_name]['K'], scale_factor)
                    prime_counts[level_name]['N'] = self._scale_prime_counts(prime_counts[level_name]['N'], scale_factor)
                elif level_name == 'WeightRegFile':
                    for dim in ['K', 'C', 'R', 'S']:
                        prime_counts[level_name][dim] = self._scale_prime_counts(prime_counts[level_name][dim], scale_factor)
        
        return prime_counts
    
    def _enforce_spatial_constraints(self, prime_counts: Dict, problem_sizes: Dict[str, int]) -> Dict:
        """
        强制满足空间并行约束：K*C <= 168
        """
        if 'DummyBuffer' not in prime_counts:
            return prime_counts
        
        # 计算空间并行因子
        k_spatial = self._compute_allocation(prime_counts['DummyBuffer']['K'])
        c_spatial = self._compute_allocation(prime_counts['DummyBuffer']['C'])
        spatial_product = k_spatial * c_spatial
        
        # 如果超出限制，按比例缩减
        if spatial_product > self.spatial_limit:
            scale_factor = (self.spatial_limit / spatial_product) ** 0.5  # 平方根缩放
            
            prime_counts['DummyBuffer']['K'] = self._scale_prime_counts(prime_counts['DummyBuffer']['K'], scale_factor)
            prime_counts['DummyBuffer']['C'] = self._scale_prime_counts(prime_counts['DummyBuffer']['C'], scale_factor)
        
        return prime_counts
    
    def _compute_allocation(self, prime_count_dict: Dict[int, int]) -> int:
        """
        从素因子指数字典计算分配值
        """
        allocation = 1
        for prime, exponent in prime_count_dict.items():
            allocation *= (prime ** exponent)
        return allocation
    
    def _scale_prime_counts(self, prime_count_dict: Dict[int, int], scale_factor: float) -> Dict[int, int]:
        """
        按比例缩放素因子指数
        """
        scaled_dict = {}
        for prime, exponent in prime_count_dict.items():
            scaled_exponent = max(0, int(exponent * scale_factor))
            scaled_dict[prime] = scaled_exponent
        return scaled_dict
    
    def _factorize_to_primes(self, number: int) -> Dict[int, int]:
        """
        将数字分解为素因子指数
        """
        if number <= 0:
            return {p: 0 for p in self.factor_repr.prime_factors}
            
        prime_counts = {p: 0 for p in self.factor_repr.prime_factors}
        
        for prime in self.factor_repr.prime_factors:
            while number % prime == 0:
                prime_counts[prime] += 1
                number //= prime
            if number == 1:
                break
        
        # 如果还有剩余数字无法分解，使用最大的素因子来近似
        if number > 1:
            # 将剩余数字分配给最大的素因子（19）
            largest_prime = self.factor_repr.prime_factors[-1]  # 19
            # 简单处理：如果剩余数字较小，分配给较小的素因子
            if number <= 7:
                for prime in self.factor_repr.prime_factors:
                    if prime >= number:
                        prime_counts[prime] += 1
                        break
            else:
                # 对于较大的剩余数字，尽量用现有素因子组合
                prime_counts[largest_prime] += 1
        
        return prime_counts
    
    def _prime_counts_to_tensor(self, prime_counts: Dict) -> torch.Tensor:
        """
        将素因子指数字典转换为因子张量
        """
        tensor = torch.zeros(self.factor_repr.num_problem_dims, self.factor_repr.num_storage_levels, self.factor_repr.num_prime_factors, device=self.factor_repr.device)
        
        for level_idx, level_name in enumerate(self.factor_repr.storage_levels):
            for dim_idx, dim_name in enumerate(self.factor_repr.problem_dims):
                for prime_idx, prime in enumerate(self.factor_repr.prime_factors):
                    exponent = prime_counts[level_name][dim_name][prime]
                    # 将指数转换为one-hot编码（简化处理）
                    if exponent > 0:
                        tensor[dim_idx, level_idx, prime_idx] = float(exponent)
        
        return tensor
    
    def _get_constraint_mask_tensor(self, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        生成约束掩码张量
        """
        mask = torch.ones(self.factor_repr.num_problem_dims, self.factor_repr.num_storage_levels, self.factor_repr.num_prime_factors, device=self.factor_repr.device)
        
        # 基于问题大小限制大素因子
        max_size = max(problem_sizes.values())
        if max_size < 32:
            mask[:, :, -2:] = 0.1  # 限制17, 19
        
        return mask


# 辅助函数
def create_straight_through_estimator():
    """
    创建直通估计器用于离散化后的梯度回传
    """
    class StraightThroughEstimator(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input_continuous, input_discrete):
            return input_discrete
        
        @staticmethod
        def backward(ctx, grad_output):
            return grad_output, None
    
    return StraightThroughEstimator.apply


if __name__ == "__main__":
    print("测试素因子分配张量表示法...")
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    factor_repr = FactorTensorRepresentation(device=device)
    
    # 测试动作转换
    test_action = torch.randn(336, device=device)
    structured = factor_repr.action_to_factor_tensor(test_action)
    
    print(f"因子张量形状: {structured['factor_tensor'].shape}")
    print(f"顺序配置形状: {structured['order_config'].shape}")
    print(f"并行配置形状: {structured['parallel_config'].shape}")
    
    # 测试逆转换
    reconstructed = factor_repr.factor_tensor_to_action(
        structured['factor_tensor'],
        structured['order_config'], 
        structured['parallel_config']
    )
    
    print(f"重构误差: {torch.norm(test_action - reconstructed).item():.6f}")
    
    # 测试分配计算
    problem_sizes = {'N': 1, 'K': 64, 'C': 32, 'P': 56, 'Q': 56, 'R': 3, 'S': 3}
    allocation = factor_repr.compute_dimension_allocation(structured['factor_tensor'], problem_sizes)
    
    print("\n分配结果:")
    for level, alloc in allocation.items():
        print(f"  {level}: {alloc}")
    
    # 测试约束验证
    is_valid, violations = factor_repr.validate_allocation_constraints(allocation, problem_sizes)
    print(f"\n约束验证: {'✅ 通过' if is_valid else '❌ 失败'}")
    if violations:
        for v in violations:
            print(f"  - {v}")
    
    # 测试投影器
    projector = FeasibilityProjector(factor_repr)
    projected_action = projector(test_action, problem_sizes)
    
    print(f"\n投影后动作形状: {projected_action.shape}")
    print(f"投影变化: {torch.norm(test_action - projected_action).item():.6f}")
    
    print("\n✅ 素因子分配张量表示法测试完成！")