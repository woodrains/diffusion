#!/usr/bin/env python3
"""
纯数学的动作→mapping映射：无人工偏好，让RL自己学习最优策略
"""

import numpy as np
import math
from typing import List, Dict, Any

class PureActionMapper:
    """纯数学的动作到mapping映射器"""
    
    def __init__(self):
        # Eyeriss硬件约束（仅用于确保语法正确性，不预判策略）
        self.hw_constraints = {
            'max_pe_instances': 256,
            'buffer_capacities': {
                'PsumRegFile': 4,
                'WeightRegFile': 48, 
                'InputRegFile': 3,
                'GlobalBuffer': 32768
            }
        }
        
        # 映射结构：6层buffer × 7维度 = 42个factor参数
        self.buffer_levels = ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer', 'DRAM']
        self.dimensions = ['R', 'S', 'P', 'Q', 'N', 'K', 'C']
    
    def action_to_factors_matrix(self, action: np.ndarray, dimension_sizes: List[int]) -> np.ndarray:
        """
        将336维动作映射为6×7的因子矩阵
        每个元素表示该buffer级别在该维度上的因子
        
        约束：每列乘积必须等于对应的dimension_size
        """
        # 重塑动作为21×16矩阵，然后提取6×7的因子部分
        action_2d = action.reshape(21, 16)
        
        # 使用前6行和前7列作为因子权重
        factor_weights = action_2d[:6, :7]  # 6个buffer × 7个维度
        
        # 将权重转换为因子分配
        factors_matrix = np.ones((6, 7), dtype=int)  # 初始化为全1
        
        N, K, C, P, Q, R, S = dimension_sizes
        dim_values = [R, S, P, Q, N, K, C]
        
        for dim_idx, dim_size in enumerate(dim_values):
            if dim_size > 1:
                # 🔥 纯数学映射：将动作权重转换为因子分配
                weights = np.abs(factor_weights[:, dim_idx])  # 取绝对值作为分配权重
                weights = weights / weights.sum()  # 归一化
                
                # 获取该维度的所有因子
                factors = self._get_dimension_factors(dim_size)
                
                # 将权重分配给各个buffer级别
                allocated_factors = self._allocate_factors_by_weights(factors, weights)
                factors_matrix[:, dim_idx] = allocated_factors
        
        return factors_matrix
    
    def _get_dimension_factors(self, dim_size: int) -> List[int]:
        """获取维度的所有因子"""
        factors = []
        for i in range(1, dim_size + 1):
            if dim_size % i == 0:
                factors.append(i)
        return factors
    
    def _allocate_factors_by_weights(self, factors: List[int], weights: np.ndarray) -> List[int]:
        """
        🔥 纯数学因子分配：将维度的质因子根据动作权重分配给6个buffer级别
        """
        num_levels = len(weights)
        allocated = [1] * num_levels
        
        if len(factors) <= 1:
            return allocated
        
        # 获取质因子分解
        prime_factors = self._get_prime_factorization(factors[-1])  # 使用最大因子（即维度本身）
        
        # 根据权重分配质因子
        weights_normalized = np.abs(weights) / (np.sum(np.abs(weights)) + 1e-8)
        
        for prime, count in prime_factors.items():
            # 将该质因子的所有实例分配给权重最高的几个level
            for _ in range(count):
                if np.sum(weights_normalized) > 0:
                    # 按权重概率选择level
                    level_idx = np.random.choice(num_levels, p=weights_normalized)
                    allocated[level_idx] *= prime
                    
                    # 降低已选择level的权重，增加多样性
                    weights_normalized[level_idx] *= 0.8
                    weights_normalized = weights_normalized / (np.sum(weights_normalized) + 1e-8)
        
        return allocated
    
    def _get_prime_factorization(self, n: int) -> Dict[int, int]:
        """获取质因子分解"""
        factors = {}
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors[d] = factors.get(d, 0) + 1
                n //= d
            d += 1
        if n > 1:
            factors[n] = factors.get(n, 0) + 1
        return factors
    
    def factors_matrix_to_mapping(
        self, 
        factors_matrix: np.ndarray, 
        spatial_factors: np.ndarray,
        dimension_sizes: List[int],
        permutation: str = "RSPQNKC"
    ) -> List[Dict[str, Any]]:
        """将因子矩阵转换为完整的Timeloop mapping格式（包含spatial层）"""
        N, K, C, P, Q, R, S = dimension_sizes
        dim_names = ['R', 'S', 'P', 'Q', 'N', 'K', 'C']
        
        mapping = []
        
        for level_idx, buffer_name in enumerate(self.buffer_levels):
            # 获取该级别的temporal因子
            level_factors = factors_matrix[level_idx]
            
            # 构建temporal factors字符串
            factor_parts = []
            for dim_idx, dim_name in enumerate(dim_names):
                factor_parts.append(f"{dim_name}={level_factors[dim_idx]}")
            factors_str = " ".join(factor_parts)
            
            # 添加temporal mapping
            mapping.append({
                'target': buffer_name,
                'type': 'temporal',
                'factors': factors_str,
                'permutation': permutation
            })
            
            # 🔥 关键修复：为DummyBuffer和GlobalBuffer添加spatial mapping
            if buffer_name in ['DummyBuffer', 'GlobalBuffer']:
                # 使用spatial_factors为spatial层分配因子
                spatial_k = spatial_factors[level_idx * 2] if level_idx * 2 < len(spatial_factors) else 1
                spatial_c = spatial_factors[level_idx * 2 + 1] if level_idx * 2 + 1 < len(spatial_factors) else 1
                
                # 确保spatial因子不超过PE约束
                if spatial_k * spatial_c > self.hw_constraints['max_pe_instances']:
                    scale = math.sqrt(self.hw_constraints['max_pe_instances'] / (spatial_k * spatial_c))
                    spatial_k = max(1, int(spatial_k * scale))
                    spatial_c = max(1, int(spatial_c * scale))
                
                spatial_factors_str = f"R=1 S=1 P=1 Q=1 N=1 K={spatial_k} C={spatial_c}"
                mapping.append({
                    'target': buffer_name,
                    'type': 'spatial',
                    'factors': spatial_factors_str,
                    'permutation': permutation
                })
            
            # 添加datatype配置
            if buffer_name == 'PsumRegFile':
                datatype_config = {'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']}
            elif buffer_name == 'WeightRegFile':
                datatype_config = {'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']}
            elif buffer_name == 'InputRegFile':
                datatype_config = {'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']}
            elif buffer_name == 'DummyBuffer':
                datatype_config = {'bypass': ['Inputs', 'Weights', 'Outputs']}
            elif buffer_name == 'GlobalBuffer':
                datatype_config = {'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']}
            else:  # DRAM
                datatype_config = {'keep': ['Inputs', 'Outputs', 'Weights']}
            
            datatype_config.update({'target': buffer_name, 'type': 'datatype'})
            mapping.append(datatype_config)
        
        return mapping
    
    def action_to_mapping(
        self,
        action: np.ndarray,
        dimension_sizes: List[int],
        order_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        🔥 核心：纯数学的336维动作 → mapping配置
        无人工偏好，完全由动作驱动
        """
        # Step 1: 动作 → permutation
        base_perm = "RSPQNKC"
        perm_chars = list(base_perm)
        if len(order_action) >= len(perm_chars):
            order_weights = order_action[:len(perm_chars)]
            sorted_indices = np.argsort(-order_weights)
            permutation = ''.join([perm_chars[i] for i in sorted_indices])
        else:
            permutation = base_perm
        
        # Step 2: 动作 → temporal因子矩阵
        factors_matrix = self.action_to_factors_matrix(action, dimension_sizes)
        
        # Step 3: 动作 → spatial因子（从动作向量的另一部分提取）
        action_2d = action.reshape(21, 16)
        spatial_weights = action_2d[6:8, :4].flatten()  # 使用第7-8行，前4列作为spatial权重
        spatial_factors = self._extract_spatial_factors(spatial_weights, dimension_sizes)
        
        # Step 4: 验证约束并修复
        factors_matrix = self._enforce_constraints(factors_matrix, dimension_sizes)
        
        # Step 5: 因子矩阵 → mapping配置
        mapping = self.factors_matrix_to_mapping(factors_matrix, spatial_factors, dimension_sizes, permutation)
        
        # 验证最终结果
        self._verify_mapping_correctness(factors_matrix, dimension_sizes)
        
        return {'mapping': mapping}
    
    def _extract_spatial_factors(self, spatial_weights: np.ndarray, dimension_sizes: List[int]) -> np.ndarray:
        """从动作权重提取spatial因子"""
        N, K, C, P, Q, R, S = dimension_sizes
        
        # 将权重映射为spatial因子（只对K和C，因为Eyeriss主要在K/C维度做spatial并行）
        k_spatial_weight = spatial_weights[0] if len(spatial_weights) > 0 else 0.0
        c_spatial_weight = spatial_weights[1] if len(spatial_weights) > 1 else 0.0
        
        # 将权重转换为因子（1到16的范围）
        k_spatial = max(1, min(16, int(abs(k_spatial_weight) * 15) + 1))
        c_spatial = max(1, min(16, int(abs(c_spatial_weight) * 15) + 1))
        
        # 确保不超过PE实例限制
        if k_spatial * c_spatial > self.hw_constraints['max_pe_instances']:
            scale = math.sqrt(self.hw_constraints['max_pe_instances'] / (k_spatial * c_spatial))
            k_spatial = max(1, int(k_spatial * scale))
            c_spatial = max(1, int(c_spatial * scale))
        
        # 返回spatial因子数组：[DummyBuffer_K, DummyBuffer_C, GlobalBuffer_K, GlobalBuffer_C, ...]
        return np.array([k_spatial, c_spatial, 1, 1, 1, 1, 1, 1])
    
    def _enforce_constraints(self, factors_matrix: np.ndarray, dimension_sizes: List[int]) -> np.ndarray:
        """强制约束：确保因子乘积匹配维度大小 + 容量约束，但不改变策略意图"""
        N, K, C, P, Q, R, S = dimension_sizes
        dim_values = [R, S, P, Q, N, K, C]
        
        # Step 1: 修复因子乘积
        for dim_idx, target_size in enumerate(dim_values):
            if target_size > 1:
                column = factors_matrix[:, dim_idx]
                current_product = np.prod(column)
                
                if current_product != target_size:
                    # 最小修正：调整最大的因子使乘积匹配
                    max_idx = np.argmax(column)
                    other_product = np.prod([column[i] for i in range(len(column)) if i != max_idx])
                    if other_product > 0:
                        factors_matrix[max_idx, dim_idx] = target_size // other_product
                    else:
                        # 如果other_product为0，重置整列
                        factors_matrix[:, dim_idx] = 1
                        factors_matrix[0, dim_idx] = target_size
        
        # Step 2: 🔥 关键：容量约束检查与修复
        factors_matrix = self._enforce_capacity_constraints(factors_matrix, dimension_sizes)
        
        return factors_matrix
    
    def _enforce_capacity_constraints(self, factors_matrix: np.ndarray, dimension_sizes: List[int]) -> np.ndarray:
        """🔥 智能容量约束：保持因子乘积不变，通过因子重分配满足容量限制"""
        N, K, C, P, Q, R, S = dimension_sizes
        
        # 容量检查配置：(level_idx, buffer_name, 相关维度, 容量字节)
        # 🔥 关键修复：更严格的容量约束（直接使用元素数量，不是字节）
        capacity_checks = [
            (0, 'PsumRegFile', ['P', 'Q'], 1),  # 4字节/4字节每元素=1元素 
            (1, 'WeightRegFile', ['K', 'C', 'R', 'S'], 12),  # 48字节/4字节每元素=12元素
            (2, 'InputRegFile', ['C', 'P', 'Q', 'R', 'S'], 3),  # 12字节/4字节每元素=3元素
        ]
        
        for level_idx, buffer_name, relevant_dims, capacity_bytes in capacity_checks:
            # 计算当前tile大小（字节）
            tile_size = 1
            relevant_dim_indices = []
            for dim_name in relevant_dims:
                dim_idx = ['R', 'S', 'P', 'Q', 'N', 'K', 'C'].index(dim_name)
                tile_size *= factors_matrix[level_idx, dim_idx]
                relevant_dim_indices.append(dim_idx)
            
            tile_bytes = tile_size * 4  # 假设每元素4字节
            
            if tile_bytes > capacity_bytes:
                print(f"[CAPACITY] {buffer_name}容量溢出: {tile_bytes}>{capacity_bytes}字节，重分配因子")
                
                # 🔥 关键：保持乘积不变的因子重分配
                for dim_idx in relevant_dim_indices:
                    current_factor = factors_matrix[level_idx, dim_idx]
                    if current_factor > 1:
                        # 将该因子转移到下一层（如果不是最后一层）
                        if level_idx < len(self.buffer_levels) - 1:
                            # 转移到下一层
                            factors_matrix[level_idx + 1, dim_idx] *= current_factor
                            factors_matrix[level_idx, dim_idx] = 1
                            
                            # 重新检查容量
                            new_tile_size = 1
                            for check_dim_name in relevant_dims:
                                check_dim_idx = ['R', 'S', 'P', 'Q', 'N', 'K', 'C'].index(check_dim_name)
                                new_tile_size *= factors_matrix[level_idx, check_dim_idx]
                            
                            new_tile_bytes = new_tile_size * 4
                            if new_tile_bytes <= capacity_bytes:
                                print(f"[CAPACITY] ✅ 因子转移成功: {buffer_name} {tile_bytes}→{new_tile_bytes}字节")
                                break
                        else:
                            # 最后一层，只能强制缩减
                            factors_matrix[level_idx, dim_idx] = 1
        
        return factors_matrix
    
    def _verify_mapping_correctness(self, factors_matrix: np.ndarray, dimension_sizes: List[int]):
        """验证mapping正确性"""
        N, K, C, P, Q, R, S = dimension_sizes
        dim_values = [R, S, P, Q, N, K, C]
        
        for dim_idx, expected in enumerate(dim_values):
            actual = np.prod(factors_matrix[:, dim_idx])
            if actual != expected:
                raise ValueError(f"维度{self.dimensions[dim_idx]}因子乘积{actual}不等于期望值{expected}")
        
        print(f"[PURE_MAPPING] ✅ 因子乘积验证通过")


def get_pure_action_mapper() -> PureActionMapper:
    """获取纯数学动作映射器"""
    global _global_pure_mapper
    if '_global_pure_mapper' not in globals():
        _global_pure_mapper = PureActionMapper()
    return _global_pure_mapper
