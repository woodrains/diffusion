#!/usr/bin/env python3
"""
可行性投影器（Feasibility Projector）
实现整数格投影：按维度-层级-素数分配整数指数并满足乘积约束
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, Any
from .factor_tensor_representation import FactorTensorRepresentation


class FeasibilityProjector(nn.Module):
    """可行性投影器
    
    将连续动作投影到可行的整数格点上，确保满足：
    1. 整数指数约束
    2. 乘积等于目标维度大小
    3. 硬件容量限制
    4. 空间并行约束
    """
    
    def __init__(self, device: torch.device = None):
        super().__init__()
        self.device = device or torch.device('cpu')
        self.factor_repr = FactorTensorRepresentation(device=self.device)
        
        # 投影参数
        self.max_iterations = 100
        self.tolerance = 1e-6
        
    def forward(
        self, 
        action: torch.Tensor, 
        problem_sizes: Dict[str, int],
        projection_mode: str = "hard"
    ) -> Tuple[torch.Tensor, bool]:
        """
        执行可行性投影
        
        Args:
            action: 输入动作张量 [batch_size, 336]
            problem_sizes: 问题维度大小字典
            projection_mode: 投影模式 ("hard" | "soft")
            
        Returns:
            projected_action: 投影后的动作
            is_feasible: 是否可行
        """
        if projection_mode == "hard":
            return self._hard_projection(action, problem_sizes)
        elif projection_mode == "soft":
            return self._soft_projection(action, problem_sizes)
        else:
            raise ValueError(f"未知投影模式: {projection_mode}")
    
    def _hard_projection(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> Tuple[torch.Tensor, bool]:
        """
        硬投影：强制满足所有约束
        """
        try:
            # 转换为素因子张量
            factor_result = self.factor_repr.action_to_factor_tensor(
                action, problem_sizes
            )
            
            # 提取因子张量
            factor_tensor = factor_result['factor_tensor']
            
            # 离散化为整数指数
            prime_counts = self.factor_repr.discretize_to_prime_counts(
                factor_tensor, problem_sizes
            )
            
            # 验证约束（prime_counts是字典格式）
            is_feasible = self._validate_constraints_dict(prime_counts, problem_sizes)
            
            if not is_feasible:
                # 尝试修复约束违反
                prime_counts = self._repair_constraints_dict(prime_counts, problem_sizes)
                is_feasible = self._validate_constraints_dict(prime_counts, problem_sizes)
            
            # 如果修复成功，重新构建动作
            if is_feasible:
                # 从修复后的素因子计数重新构建因子张量
                try:
                    # 将prime_counts转换回因子张量
                    repaired_factor_tensor = self._prime_counts_to_factor_tensor(prime_counts)
                    
                    # 保持原有的order和parallel配置
                    factor_result = self.factor_repr.action_to_factor_tensor(action, problem_sizes)
                    order_config = factor_result['order_config']
                    parallel_config = factor_result['parallel_config']
                    
                    # 关键修复：直接使用修复后的素因子计数重构动作，避免因子张量的往返转换
                    # 因为factor_tensor_to_action -> action_to_factor_tensor会导致精度损失
                    
                    # 直接从修复后的素因子计数构建动作
                    # 首先构建一个新的因子张量，确保logits足够尖锐
                    device = action.device
                    sharp_factor_tensor = torch.zeros(7, 5, 8, device=device)
                    
                    # 为每个维度和层级设置尖锐的logits
                    for dim_idx, dim_name in enumerate(self.factor_repr.problem_dims):
                        for level_idx, level_name in enumerate(self.factor_repr.storage_levels):
                            if level_name in prime_counts and dim_name in prime_counts[level_name]:
                                level_counts = prime_counts[level_name][dim_name]
                                
                                # 找到选中的素数
                                selected_prime_idx = None
                                for prime, count in level_counts.items():
                                    if count > 0 and prime in self.factor_repr.prime_factors:
                                        selected_prime_idx = self.factor_repr.prime_factors.index(prime)
                                        break
                                
                                if selected_prime_idx is not None:
                                    # 设置尖锐的logits：选中的素数为高值，其他为低值
                                    sharp_factor_tensor[dim_idx, level_idx, :] = -10.0
                                    sharp_factor_tensor[dim_idx, level_idx, selected_prime_idx] = 10.0
                                else:
                                    # 如果没有选中素数，设置为很低的值确保不选择任何素数
                                    sharp_factor_tensor[dim_idx, level_idx, :] = -10.0
                            else:
                                # 如果没有分配，设置为很低的值确保不选择任何素数
                                sharp_factor_tensor[dim_idx, level_idx, :] = -10.0
                    
                    # 使用尖锐的因子张量重构动作
                    projected_action = self.factor_repr.factor_tensor_to_action(
                        sharp_factor_tensor, order_config, parallel_config
                    )
                        
                except Exception as e:
                    print(f"重构动作失败: {e}")
                    projected_action = action.clone()
            else:
                projected_action = action.clone()
            
            return projected_action, is_feasible
            
        except Exception as e:
            print(f"硬投影失败: {e}")
            import traceback
            traceback.print_exc()
            return action.clone(), False
    
    def _soft_projection(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> Tuple[torch.Tensor, bool]:
        """
        软投影：尽量满足约束，允许轻微违反
        """
        try:
            # 获取约束掩码
            constraint_mask = self.factor_repr.get_constraint_mask(
                problem_sizes, action.device
            )
            
            # 应用约束掩码
            masked_action = action * constraint_mask.view(1, -1)
            
            # 轻度正则化
            projected_action = self._apply_soft_constraints(masked_action, problem_sizes)
            
            return projected_action, True
            
        except Exception as e:
            print(f"软投影失败: {e}")
            return action.clone(), False
    
    def _validate_constraints(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> bool:
        """
        验证约束是否满足（张量格式）
        """
        try:
            # 验证指数求和约束
            target_exponents = self.factor_repr._compute_target_exponents(problem_sizes)
            
            for dim_idx, dim_name in enumerate(['M', 'C', 'R', 'S', 'N', 'P', 'Q']):
                if dim_name in target_exponents:
                    # 计算该维度在所有层级的指数总和
                    total_exponent = prime_counts[0, dim_idx, :, :].sum().item()
                    expected = target_exponents[dim_name]
                    
                    # 允许小的误差
                    if abs(total_exponent - expected) > 2:
                        return False
            
            # 验证容量约束
            if not self._check_capacity_constraints(prime_counts, problem_sizes):
                return False
            
            # 验证空间并行约束
            if not self._check_spatial_constraints(prime_counts, problem_sizes):
                return False
            
            return True
            
        except Exception:
            return False
    
    def _validate_constraints_dict(self, prime_counts: Dict, problem_sizes: Dict[str, int]) -> bool:
        """
        验证约束是否满足（字典格式）
        """
        try:
            # 验证乘积约束：每个维度的所有层因子乘积 = 目标大小
            for dim_name in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']:
                target_size = problem_sizes.get(dim_name, 1)
                if target_size <= 1:
                    continue
                    
                total_product = 1
                
                # 遍历所有存储层级
                for level_name in prime_counts.keys():
                    level_product = 1
                    if dim_name in prime_counts[level_name]:
                        for prime, count in prime_counts[level_name][dim_name].items():
                            if count > 0:
                                level_product *= (prime ** count)
                    total_product *= level_product
                
                # 允许一定的数值误差
                if abs(total_product - target_size) > 1e-6:
                    print(f"维度 {dim_name}: 目标={target_size}, 实际={total_product}")
                    return False
            
            return True
            
        except Exception as e:
            print(f"约束验证异常: {e}")
            return False
    
    def _check_capacity_constraints(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> bool:
        """
        检查容量约束
        """
        try:
            # 定义层容量限制
            layer_capacity_limits = {
                0: 1000000,  # DRAM
                1: 256000,   # L2
                2: 16000,    # L1
                3: 512       # RF
            }
            
            primes = [2, 3, 5, 7, 11, 13, 17, 19]
            
            for level in range(4):
                level_capacity = 1
                for dim_idx in range(7):
                    for prime_idx in range(8):
                        exponent = prime_counts[0, dim_idx, level, prime_idx].item()
                        level_capacity *= (primes[prime_idx] ** exponent)
                
                if level_capacity > layer_capacity_limits[level]:
                    return False
            
            return True
            
        except Exception:
            return False
    
    def _check_spatial_constraints(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> bool:
        """
        检查空间并行约束
        """
        try:
            # K×C<=168约束
            K = problem_sizes.get('M', 1) * problem_sizes.get('R', 1) * problem_sizes.get('S', 1)
            C = problem_sizes.get('C', 1)
            
            if K * C > 168:
                # 检查大素因子使用限制
                large_prime_usage = 0
                for dim_idx in range(7):
                    for level in range(4):
                        large_prime_usage += prime_counts[0, dim_idx, level, 6].item()  # 17
                        large_prime_usage += prime_counts[0, dim_idx, level, 7].item()  # 19
                
                if large_prime_usage > 3:
                    return False
            
            return True
            
        except Exception:
            return False
    
    def _repair_constraints(self, prime_counts: Dict[str, Dict[str, Dict[str, int]]], problem_sizes: Dict[str, int]) -> Dict[str, Dict[str, Dict[str, int]]]:
        """
        修复约束违反
        """
        import copy
        repaired_counts = copy.deepcopy(prime_counts)
        
        try:
            # 简单修复：确保每个维度的分配不超过问题大小
            for level_name, level_counts in repaired_counts.items():
                for dim_name, dim_counts in level_counts.items():
                    problem_size = problem_sizes.get(dim_name, 1)
                    
                    # 计算当前分配
                    current_allocation = 1
                    for prime, exponent in dim_counts.items():
                        if exponent > 0:
                            current_allocation *= (prime ** exponent)
                    
                    # 如果超过问题大小，减少指数
                    if current_allocation > problem_size:
                        # 简单策略：将所有指数设为0
                        for prime in dim_counts:
                            dim_counts[prime] = 0
            
                return repaired_counts
            
        except Exception:
            return prime_counts
    
    def _prime_counts_to_factor_tensor(self, prime_counts: Dict) -> torch.Tensor:
        """
        将素因子计数字典转换回因子张量
        
        Args:
            prime_counts: 素因子计数字典
            
        Returns:
            factor_tensor: (7, 5, 8) 因子张量
        """
        # 创建空的因子张量 (7, 5, 8)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        factor_tensor = torch.zeros(7, 5, 8, device=device)
        
        # 维度映射
        dim_to_idx = {'N': 0, 'K': 1, 'C': 2, 'P': 3, 'Q': 4, 'R': 5, 'S': 6}
        
        # 存储层级映射
        level_to_idx = {
            'PsumRegFile': 0,
            'WeightRegFile': 1, 
            'InputRegFile': 2,
            'DummyBuffer': 3,
            'GlobalBuffer': 4
        }
        
        # 素数映射 (8个素数)
        primes = [2, 3, 5, 7, 11, 13, 17, 19]
        prime_to_idx = {p: i for i, p in enumerate(primes)}
        
        try:
            for level_name, level_counts in prime_counts.items():
                if level_name in level_to_idx:
                    level_idx = level_to_idx[level_name]
                    
                    for dim_name, dim_counts in level_counts.items():
                        if dim_name in dim_to_idx:
                            dim_idx = dim_to_idx[dim_name]
                            
                            # 首先将所有素数设置为低logit值
                            factor_tensor[dim_idx, level_idx, :] = -5.0
                            
                            # 然后为选中的素数设置高logit值
                            for prime, count in dim_counts.items():
                                if count > 0 and prime in prime_to_idx:
                                    prime_idx = prime_to_idx[prime]
                                    # 选中的素数设置高logit值，值与指数成正比
                                    factor_tensor[dim_idx, level_idx, prime_idx] = 5.0 + float(count)
            
            return factor_tensor
            
        except Exception as e:
            print(f"转换因子张量失败: {e}")
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            return torch.zeros(7, 5, 8, device=device)
    
    def _repair_constraints_dict(self, prime_counts: Dict, problem_sizes: Dict[str, int]) -> Dict:
        """
        修复字典格式的约束违反
        """
        import copy
        repaired_counts = copy.deepcopy(prime_counts)
        
        try:
            # 修复每个维度的乘积约束
            for dim_name in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']:
                target_size = problem_sizes.get(dim_name, 1)
                if target_size <= 1:
                    continue
                    
                # 计算当前乘积
                current_product = 1
                for level_name in repaired_counts.keys():
                    if dim_name in repaired_counts[level_name]:
                        for prime, count in repaired_counts[level_name][dim_name].items():
                            if count > 0:
                                current_product *= (prime ** count)
                
                # 如果乘积不匹配，简单修复：将所有层的该维度因子重置
                if abs(current_product - target_size) > 1e-6:
                    print(f"修复维度 {dim_name}: {current_product} -> {target_size}")
                    
                    # 重置所有层的该维度
                    for level_name in repaired_counts.keys():
                        if dim_name in repaired_counts[level_name]:
                            for prime in repaired_counts[level_name][dim_name]:
                                repaired_counts[level_name][dim_name][prime] = 0
                    
                    # 将目标大小分解为素因子并分配到不同层级（每层级最多一个素因子）
                    remaining = target_size
                    primes = [2, 3, 5, 7, 11, 13, 17, 19]
                    level_names = list(repaired_counts.keys())
                    level_idx = 0
                    
                    for prime in primes:
                        if remaining % prime == 0 and level_idx < len(level_names):
                            level_name = level_names[level_idx]
                            if dim_name in repaired_counts[level_name] and prime in repaired_counts[level_name][dim_name]:
                                # 每个层级最多分配一个该素因子
                                repaired_counts[level_name][dim_name][prime] = 1
                                remaining //= prime
                                level_idx += 1
                    
                    # 如果还有剩余，继续分配到剩余层级
                    while remaining > 1 and level_idx < len(level_names):
                        for prime in primes:
                            if remaining % prime == 0 and level_idx < len(level_names):
                                level_name = level_names[level_idx]
                                if dim_name in repaired_counts[level_name] and prime in repaired_counts[level_name][dim_name]:
                                    repaired_counts[level_name][dim_name][prime] = 1
                                    remaining //= prime
                                    level_idx += 1
                                    break
                        else:
                            break
                    
                    # 如果还有剩余（非素因子），记录警告
                    if remaining > 1:
                        print(f"警告：维度 {dim_name} 的目标大小 {target_size} 包含大素因子 {remaining}")
            
            return repaired_counts
            
        except Exception:
            return prime_counts
    
    def _apply_soft_constraints(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        应用软约束
        """
        # 简单的软约束：限制动作范围
        projected_action = torch.clamp(action, -3.0, 3.0)
        
        # 添加轻微的正则化
        noise = torch.randn_like(projected_action) * 0.01
        projected_action = projected_action + noise
        
        return projected_action