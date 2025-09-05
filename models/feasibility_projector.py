#!/usr/bin/env python3
"""
可行性投影器 - 硬约束投影的核心组件
实现整数格投影：将连续动作投影到满足所有约束的离散可行域
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import math
from .factor_tensor_representation import FactorTensorRepresentation


class StraightThroughEstimator(torch.autograd.Function):
    """
    直通估计器（STE）：前向传播离散化，反向传播保持梯度
    """
    
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor) -> torch.Tensor:
        # 前向：四舍五入到最近整数
        return torch.round(input_tensor)
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # 反向：直接传递梯度
        return grad_output


class FeasibilityProjector(nn.Module):
    """
    可行性投影器：将连续动作投影到满足硬约束的离散可行域
    
    核心约束：
    1. 乘积约束：每个维度所有层的因子乘积 = 目标维度大小
    2. 容量约束：每层数据占用 <= 缓冲区容量
    3. 空间并行约束：K×C <= 168（PE阵列限制）
    4. 整数约束：所有因子必须是正整数
    """
    
    def __init__(self, device: str = "cuda:0"):
        super().__init__()
        self.device = device
        self.factor_repr = FactorTensorRepresentation(device=device)
        self.ste = StraightThroughEstimator.apply
        
        # 投影参数
        self.max_iterations = 50  # 最大迭代次数
        self.tolerance = 1e-6     # 收敛容差
        
    def forward(
        self, 
        action: torch.Tensor, 
        problem_sizes: Dict[str, int],
        projection_mode: str = "hard"
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        可行性投影主函数
        
        Args:
            action: (336,) 连续动作向量
            problem_sizes: 问题维度约束
            projection_mode: "hard" | "soft" | "ste"
            
        Returns:
            projected_action: 投影后的动作
            projection_info: 投影信息和统计
        """
        if projection_mode == "hard":
            return self._hard_projection(action, problem_sizes)
        elif projection_mode == "soft":
            return self._soft_projection(action, problem_sizes)
        elif projection_mode == "ste":
            return self._ste_projection(action, problem_sizes)
        else:
            raise ValueError(f"Unknown projection mode: {projection_mode}")
    
    def _hard_projection(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        硬投影：强制满足所有约束的离散投影
        """
        # 转换为因子张量
        factor_tensor = self.factor_repr.action_to_factor_tensor(action, problem_sizes)
        
        # 离散化为整数素因子计数
        prime_counts = self.factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
        
        # 迭代修正以满足约束
        corrected_counts, correction_info = self._iterative_constraint_correction(
            prime_counts, problem_sizes
        )
        
        # 验证最终结果
        validation_results = self.factor_repr.validate_factor_allocation(corrected_counts, problem_sizes)
        
        # 转换回动作空间
        projected_action = self._prime_counts_to_action(corrected_counts)
        
        projection_info = {
            "projection_mode": "hard",
            "iterations": correction_info["iterations"],
            "constraints_satisfied": all(validation_results.values()),
            "validation_results": validation_results,
            "correction_info": correction_info
        }
        
        return projected_action, projection_info
    
    def _soft_projection(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        软投影：轻度约束，主要用于训练中间步骤
        """
        # 转换为因子张量
        factor_tensor = self.factor_repr.action_to_factor_tensor(action, problem_sizes)
        
        # 应用软约束（通过损失函数引导）
        constraint_penalty = self._compute_constraint_penalty(factor_tensor, problem_sizes)
        
        # 轻度修正（保持可微性）
        corrected_tensor = factor_tensor - 0.1 * constraint_penalty
        
        # 转换回动作空间
        projected_action = self._factor_tensor_to_action(corrected_tensor)
        
        projection_info = {
            "projection_mode": "soft",
            "constraint_penalty": constraint_penalty.mean().item(),
            "constraints_satisfied": False  # 软投影不保证约束满足
        }
        
        return projected_action, projection_info
    
    def _ste_projection(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        STE投影：前向离散化，反向保持梯度
        """
        # 硬投影获得离散结果
        hard_projected, hard_info = self._hard_projection(action, problem_sizes)
        
        # 应用STE：前向使用离散结果，反向传递原始梯度
        ste_projected = self.ste(hard_projected - action) + action
        
        projection_info = hard_info.copy()
        projection_info["projection_mode"] = "ste"
        
        return ste_projected, projection_info
    
    def _iterative_constraint_correction(
        self, 
        prime_counts: torch.Tensor, 
        problem_sizes: Dict[str, int]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        迭代修正素因子分配以满足所有约束
        """
        corrected_counts = prime_counts.clone()
        iterations = 0
        correction_log = []
        
        for iteration in range(self.max_iterations):
            iterations += 1
            
            # 检查当前约束满足情况
            validation = self.factor_repr.validate_factor_allocation(corrected_counts, problem_sizes)
            
            if all(validation.values()):
                break  # 所有约束都满足
            
            # 修正乘积约束（最高优先级）
            if not validation["product_constraint"]:
                corrected_counts = self._correct_product_constraint(corrected_counts, problem_sizes)
                correction_log.append("product_constraint")
            
            # 修正容量约束
            if not validation["capacity_constraint"]:
                corrected_counts = self._correct_capacity_constraint(corrected_counts, problem_sizes)
                correction_log.append("capacity_constraint")
            
            # 修正空间并行约束
            if not validation["spatial_constraint"]:
                corrected_counts = self._correct_spatial_constraint(corrected_counts, problem_sizes)
                correction_log.append("spatial_constraint")
        
        correction_info = {
            "iterations": iterations,
            "correction_log": correction_log,
            "converged": iterations < self.max_iterations
        }
        
        return corrected_counts, correction_info
    
    def _correct_product_constraint(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        修正乘积约束：确保每个维度的因子乘积等于目标大小
        """
        corrected = prime_counts.clone()
        
        for dim_idx, dim_name in enumerate(self.factor_repr.dimensions):
            target_size = problem_sizes.get(dim_name, 1)
            if target_size <= 1:
                continue
            
            # 计算当前乘积
            current_product = 1
            for level_idx in range(len(self.factor_repr.storage_levels)):
                level_product = 1
                for prime_idx, prime in enumerate(self.factor_repr.prime_factors):
                    count = corrected[dim_idx, level_idx, prime_idx].item()
                    level_product *= (prime ** count)
                current_product *= level_product
            
            if current_product != target_size:
                # 重新分配：清零所有层，然后重新分解
                corrected[dim_idx, :, :] = 0
                
                # 将目标大小的素因子分解分配给DRAM层
                target_prime_counts = self.factor_repr._factorize_to_primes(target_size)
                dram_level_idx = len(self.factor_repr.storage_levels) - 1
                
                for prime_idx, count in enumerate(target_prime_counts):
                    if prime_idx < len(self.factor_repr.prime_factors):
                        corrected[dim_idx, dram_level_idx, prime_idx] = count
        
        return corrected
    
    def _correct_capacity_constraint(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        修正容量约束：确保每层数据占用不超过缓冲区容量
        """
        corrected = prime_counts.clone()
        
        for level_idx, level_name in enumerate(self.factor_repr.storage_levels):
            capacity = self.factor_repr.capacity_constraints[level_name]
            if capacity == float('inf'):
                continue
            
            # 计算当前层的因子
            level_factors = {}
            for dim_idx, dim_name in enumerate(self.factor_repr.dimensions):
                factor_value = 1
                for prime_idx, prime in enumerate(self.factor_repr.prime_factors):
                    count = corrected[dim_idx, level_idx, prime_idx].item()
                    factor_value *= (prime ** count)
                level_factors[dim_name] = factor_value
            
            # 估算数据占用
            estimated_usage = self.factor_repr._estimate_data_usage(level_factors, level_name)
            
            if estimated_usage > capacity:
                # 减少该层的因子分配（移动到更高层）
                reduction_factor = math.sqrt(capacity / estimated_usage)  # 保守减少
                
                for dim_idx, dim_name in enumerate(self.factor_repr.dimensions):
                    if level_factors[dim_name] > 1:
                        # 减少当前层的因子
                        old_factor = level_factors[dim_name]
                        new_factor = max(1, int(old_factor * reduction_factor))
                        
                        if new_factor < old_factor:
                            # 重新分解新因子
                            new_prime_counts = self.factor_repr._factorize_to_primes(new_factor)
                            
                            # 更新当前层
                            for prime_idx in range(len(self.factor_repr.prime_factors)):
                                corrected[dim_idx, level_idx, prime_idx] = new_prime_counts[prime_idx] if prime_idx < len(new_prime_counts) else 0
                            
                            # 将差额移动到DRAM层
                            diff_factor = old_factor // new_factor
                            if diff_factor > 1:
                                diff_prime_counts = self.factor_repr._factorize_to_primes(diff_factor)
                                dram_level_idx = len(self.factor_repr.storage_levels) - 1
                                
                                for prime_idx in range(len(self.factor_repr.prime_factors)):
                                    if prime_idx < len(diff_prime_counts):
                                        corrected[dim_idx, dram_level_idx, prime_idx] += diff_prime_counts[prime_idx]
        
        return corrected
    
    def _correct_spatial_constraint(self, prime_counts: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        修正空间并行约束：确保K×C <= 168
        """
        corrected = prime_counts.clone()
        
        # 计算当前K和C的空间并行因子
        k_spatial = 1
        c_spatial = 1
        
        # 假设DummyBuffer和GlobalBuffer贡献空间并行
        spatial_levels = ['DummyBuffer', 'GlobalBuffer']
        
        for level_name in spatial_levels:
            if level_name in self.factor_repr.storage_levels:
                level_idx = self.factor_repr.storage_levels.index(level_name)
                
                # K维度（索引1）
                k_factor = 1
                for prime_idx, prime in enumerate(self.factor_repr.prime_factors):
                    count = corrected[1, level_idx, prime_idx].item()
                    k_factor *= (prime ** count)
                k_spatial *= k_factor
                
                # C维度（索引2）
                c_factor = 1
                for prime_idx, prime in enumerate(self.factor_repr.prime_factors):
                    count = corrected[2, level_idx, prime_idx].item()
                    c_factor *= (prime ** count)
                c_spatial *= c_factor
        
        if k_spatial * c_spatial > 168:
            # 减少空间并行因子
            reduction_factor = math.sqrt(168 / (k_spatial * c_spatial))
            
            for level_name in spatial_levels:
                if level_name in self.factor_repr.storage_levels:
                    level_idx = self.factor_repr.storage_levels.index(level_name)
                    
                    # 减少K和C的空间因子
                    for dim_idx in [1, 2]:  # K和C
                        current_factor = 1
                        for prime_idx, prime in enumerate(self.factor_repr.prime_factors):
                            count = corrected[dim_idx, level_idx, prime_idx].item()
                            current_factor *= (prime ** count)
                        
                        if current_factor > 1:
                            new_factor = max(1, int(current_factor * reduction_factor))
                            new_prime_counts = self.factor_repr._factorize_to_primes(new_factor)
                            
                            # 更新当前层
                            for prime_idx in range(len(self.factor_repr.prime_factors)):
                                corrected[dim_idx, level_idx, prime_idx] = new_prime_counts[prime_idx] if prime_idx < len(new_prime_counts) else 0
                            
                            # 将差额移动到DRAM层
                            diff_factor = current_factor // new_factor
                            if diff_factor > 1:
                                diff_prime_counts = self.factor_repr._factorize_to_primes(diff_factor)
                                dram_level_idx = len(self.factor_repr.storage_levels) - 1
                                
                                for prime_idx in range(len(self.factor_repr.prime_factors)):
                                    if prime_idx < len(diff_prime_counts):
                                        corrected[dim_idx, dram_level_idx, prime_idx] += diff_prime_counts[prime_idx]
        
        return corrected
    
    def _compute_constraint_penalty(self, factor_tensor: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        计算约束违反惩罚（用于软投影）
        """
        penalty = torch.zeros_like(factor_tensor)
        
        # 乘积约束惩罚
        for dim_idx, dim_name in enumerate(self.factor_repr.dimensions):
            target_size = problem_sizes.get(dim_name, 1)
            if target_size <= 1:
                continue
            
            # 计算当前维度的总乘积（近似）
            dim_tensor = factor_tensor[dim_idx]  # (6, 7)
            
            # 应用softmax获得概率分布
            dim_probs = torch.softmax(dim_tensor, dim=-1)
            
            # 计算期望乘积
            expected_product = 1.0
            for level_idx in range(len(self.factor_repr.storage_levels)):
                level_probs = dim_probs[level_idx]
                level_expected = sum(level_probs[i] * self.factor_repr.prime_factors[i] for i in range(len(self.factor_repr.prime_factors)))
                expected_product *= level_expected
            
            # 乘积偏差惩罚
            product_error = abs(expected_product - target_size) / target_size
            penalty[dim_idx] += product_error * 0.1  # 权重系数
        
        return penalty
    
    def _prime_counts_to_action(self, prime_counts: torch.Tensor) -> torch.Tensor:
        """
        将素因子计数转换回动作空间
        """
        # 展平素因子计数张量
        flattened = prime_counts.view(-1).float()
        
        # 填充或截断到336维
        if flattened.shape[0] < 336:
            padding = torch.zeros(336 - flattened.shape[0], device=flattened.device)
            action = torch.cat([flattened, padding])
        else:
            action = flattened[:336]
        
        return action
    
    def _factor_tensor_to_action(self, factor_tensor: torch.Tensor) -> torch.Tensor:
        """
        将因子张量转换回动作空间
        """
        # 展平因子张量
        flattened = factor_tensor.view(-1)
        
        # 填充或截断到336维
        if flattened.shape[0] < 336:
            padding = torch.zeros(336 - flattened.shape[0], device=flattened.device)
            action = torch.cat([flattened, padding])
        else:
            action = flattened[:336]
        
        return action
    
    def compute_feasibility_loss(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> torch.Tensor:
        """
        计算可行性损失（用于训练）
        
        Args:
            action: 连续动作向量
            problem_sizes: 问题维度约束
            
        Returns:
            feasibility_loss: 标量损失值
        """
        # 转换为因子张量
        factor_tensor = self.factor_repr.action_to_factor_tensor(action, problem_sizes)
        
        # 离散化
        prime_counts = self.factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
        
        # 验证约束
        validation = self.factor_repr.validate_factor_allocation(prime_counts, problem_sizes)
        
        # 计算损失
        loss = 0.0
        
        # 乘积约束损失（最重要）
        if not validation["product_constraint"]:
            loss += 100.0  # 严重惩罚
        
        # 容量约束损失
        if not validation["capacity_constraint"]:
            loss += 50.0
        
        # 空间并行约束损失
        if not validation["spatial_constraint"]:
            loss += 25.0
        
        # 合法映射奖励
        if all(validation.values()):
            loss -= 10.0  # 奖励合法映射
        
        return torch.tensor(loss, device=action.device, requires_grad=True)