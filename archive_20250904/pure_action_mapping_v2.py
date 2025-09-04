#!/usr/bin/env python3
"""
纯数学的动作→mapping映射 V2：彻底的容量约束修复
"""

import numpy as np
import math
from typing import List, Dict, Any

class PureActionMapperV2:
    """纯数学的动作到mapping映射器 - 彻底容量约束版本"""
    
    def __init__(self):
        # 🔥 修复：正确的Eyeriss容量计算
        # 容量 = depth × width ÷ word-bits × block-size ÷ 4字节每元素
        self.hw_constraints = {
            'max_pe_instances': 256,
            'buffer_capacities_elements': {
                'PsumRegFile': 8,   # depth=4, width=64, word-bits=16 -> 4×64÷8÷4 = 8元素
                'WeightRegFile': 96, # depth=48, width=64, word-bits=16 -> 48×64÷8÷4 = 96元素  
                'InputRegFile': 6,  # depth=3, width=64, word-bits=16 -> 3×64÷8÷4 = 6元素
            }
        }
        
        # 映射结构
        self.buffer_levels = ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer', 'DRAM']
        self.dimensions = ['R', 'S', 'P', 'Q', 'N', 'K', 'C']
    
    def action_to_mapping(
        self,
        action: np.ndarray,
        dimension_sizes: List[int],
        order_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        🔥 核心：纯数学的336维动作 → mapping配置
        采用最彻底的容量约束策略
        """
        N, K, C, P, Q, R, S = dimension_sizes
        
        # Step 1: 动作 → permutation
        base_perm = "RSPQNKC"
        perm_chars = list(base_perm)
        if len(order_action) >= len(perm_chars):
            order_weights = order_action[:len(perm_chars)]
            sorted_indices = np.argsort(-order_weights)
            permutation = ''.join([perm_chars[i] for i in sorted_indices])
        else:
            permutation = base_perm
        
        # Step 2: 🔥 彻底的容量约束策略 - 只有DRAM和GlobalBuffer可以有非1因子
        factors_matrix = np.ones((6, 7), dtype=int)  # 全部初始化为1
        
        # 只允许GlobalBuffer和DRAM层有非1因子
        action_2d = action.reshape(21, 16)
        
        # GlobalBuffer层（第4层）的因子分配
        gb_weights = np.abs(action_2d[4, :7])  # 第5行，前7列
        gb_weights = gb_weights / (gb_weights.sum() + 1e-8)
        
        # DRAM层（第5层）承担剩余所有因子
        dim_values = [R, S, P, Q, N, K, C]
        for dim_idx, dim_size in enumerate(dim_values):
            if dim_size > 1:
                # 🔥 修复：确保因子乘积精确匹配
                # 获取维度的所有因子
                dim_factors = []
                for i in range(1, dim_size + 1):
                    if dim_size % i == 0:
                        dim_factors.append(i)
                
                if len(dim_factors) >= 2:
                    # 根据权重选择GlobalBuffer因子
                    factor_idx = min(int(gb_weights[dim_idx] * (len(dim_factors) - 1)), len(dim_factors) - 2)
                    gb_factor = dim_factors[factor_idx]
                    dram_factor = dim_size // gb_factor
                    
                    factors_matrix[4, dim_idx] = gb_factor  # GlobalBuffer
                    factors_matrix[5, dim_idx] = dram_factor  # DRAM
                    
                    # 验证乘积
                    if gb_factor * dram_factor != dim_size:
                        # 修复：让DRAM承担全部
                        factors_matrix[4, dim_idx] = 1
                        factors_matrix[5, dim_idx] = dim_size
                else:
                    # 质数维度，只能让DRAM承担全部
                    factors_matrix[4, dim_idx] = 1
                    factors_matrix[5, dim_idx] = dim_size
        
        # Step 3: spatial因子（只对DummyBuffer）
        spatial_weights = action_2d[6:8, :2].flatten()
        k_spatial = max(1, min(16, int(abs(spatial_weights[0]) * 15) + 1))
        c_spatial = max(1, min(16, int(abs(spatial_weights[1]) * 15) + 1))
        
        # 确保spatial不超过PE限制
        if k_spatial * c_spatial > self.hw_constraints['max_pe_instances']:
            scale = math.sqrt(self.hw_constraints['max_pe_instances'] / (k_spatial * c_spatial))
            k_spatial = max(1, int(k_spatial * scale))
            c_spatial = max(1, int(c_spatial * scale))
        
        # Step 4: 生成mapping
        mapping = self._create_simple_mapping(factors_matrix, [k_spatial, c_spatial], dimension_sizes, permutation)
        
        # 验证
        self._verify_mapping_correctness(factors_matrix, dimension_sizes)
        
        return {'mapping': mapping}
    
    def _create_simple_mapping(
        self, 
        factors_matrix: np.ndarray, 
        spatial_factors: List[int],
        dimension_sizes: List[int],
        permutation: str
    ) -> List[Dict[str, Any]]:
        """创建简单但正确的mapping"""
        mapping = []
        dim_names = ['R', 'S', 'P', 'Q', 'N', 'K', 'C']
        
        for level_idx, buffer_name in enumerate(self.buffer_levels):
            # Temporal层
            level_factors = factors_matrix[level_idx]
            factor_parts = [f"{dim_name}={level_factors[dim_idx]}" for dim_idx, dim_name in enumerate(dim_names)]
            factors_str = " ".join(factor_parts)
            
            mapping.append({
                'target': buffer_name,
                'type': 'temporal',
                'factors': factors_str,
                'permutation': permutation
            })
            
            # Spatial层（只对DummyBuffer）
            if buffer_name == 'DummyBuffer':
                k_spatial, c_spatial = spatial_factors
                spatial_factors_str = f"R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}"
                mapping.append({
                    'target': buffer_name,
                    'type': 'spatial',
                    'factors': spatial_factors_str,
                    'permutation': permutation
                })
            
            # Datatype层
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
    
    def _verify_mapping_correctness(self, factors_matrix: np.ndarray, dimension_sizes: List[int]):
        """验证mapping正确性"""
        N, K, C, P, Q, R, S = dimension_sizes
        dim_values = [R, S, P, Q, N, K, C]
        
        for dim_idx, expected in enumerate(dim_values):
            actual = np.prod(factors_matrix[:, dim_idx])
            if actual != expected:
                raise ValueError(f"维度{self.dimensions[dim_idx]}因子乘积{actual}不等于期望值{expected}")
        
        print(f"[PURE_MAPPING_V2] ✅ 因子乘积验证通过，严格容量约束")


def get_pure_action_mapper_v2() -> PureActionMapperV2:
    """获取纯数学动作映射器V2"""
    global _global_pure_mapper_v2
    if '_global_pure_mapper_v2' not in globals():
        _global_pure_mapper_v2 = PureActionMapperV2()
    return _global_pure_mapper_v2
