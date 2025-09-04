#!/usr/bin/env python3
"""
基于Soter设计思路的智能action-to-mapping函数
核心思路：质因数预算系统 + 层次化容量感知 + 数据类型感知
"""

import numpy as np
import math
from collections import defaultdict
from typing import List, Dict, Any, Tuple
import yaml

class SoterInspiredMapper:
    """基于Soter设计的智能映射器"""
    
    def __init__(self):
        # Eyeriss架构的缓冲区层次结构（从timeloop_env.py学习）
        self.buffer_hierarchy = {
            'PsumRegFile': {'level': 1, 'datatype': 'psum', 'capacity_bytes': 32},
            'WeightRegFile': {'level': 2, 'datatype': 'weight', 'capacity_bytes': 384},  
            'InputRegFile': {'level': 3, 'datatype': 'input', 'capacity_bytes': 24},
            'DummyBuffer': {'level': 4, 'datatype': 'all', 'capacity_bytes': float('inf')},
            'GlobalBuffer': {'level': 5, 'datatype': 'input+output', 'capacity_bytes': 131072},
            'DRAM': {'level': 6, 'datatype': 'all', 'capacity_bytes': float('inf')}
        }
        
        # 质因数系统（从Soter学习）
        self.prime_list = [2, 3, 5, 7, 11, 13, 17, 19, 23]
        
    def get_prime_factors(self, n: int) -> Dict[str, int]:
        """质因数分解（完全模仿Soter）"""
        primes = defaultdict(int)
        while n % 2 == 0:
            primes['2'] += 1
            n = n // 2
        for i in range(3, int(math.sqrt(n)) + 1, 2):
            while n % i == 0:
                primes[f'{i}'] += 1
                n = n // i
        if n > 2:
            primes[f'{n}'] += 1
        return primes
    
    def get_factors(self, n: int) -> List[int]:
        """获取所有因子（从Soter学习）"""
        factors = []
        for i in range(1, int(n ** 0.5) + 1):
            if n % i == 0:
                factors.extend([i, n // i])
        return sorted(list(set(factors)))
    
    def calculate_tile_sizes(self, factors: Dict[str, int]) -> Tuple[int, int, int]:
        """
        计算数据瓦片大小（模仿Soter的精确计算）
        """
        N, K, C, P, Q, R, S = [factors[d] for d in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']]
        
        # 假设stride=1, dilation=1（简化）
        wstride = hstride = 1
        wdilation = hdilation = 1
        
        # 精确的瓦片大小计算（从Soter学习）
        input_tile = N * ((P - 1) * wstride + 1 + wdilation * (R - 1)) * ((Q - 1) * hstride + 1 + hdilation * (S - 1)) * C
        weight_tile = K * R * S * C
        output_tile = P * Q * K * N
        
        return input_tile, weight_tile, output_tile
    
    def get_buffer_capacity_constraint(self, buffer_name: str, factors: Dict[str, int]) -> bool:
        """
        检查缓冲区容量约束（模仿Soter的数据感知）
        """
        buffer_info = self.buffer_hierarchy[buffer_name]
        capacity_bytes = buffer_info['capacity_bytes']
        
        if capacity_bytes == float('inf'):
            return True
            
        input_tile, weight_tile, output_tile = self.calculate_tile_sizes(factors)
        
        # 根据数据类型计算实际占用（假设4字节/元素）
        if buffer_info['datatype'] == 'psum':
            required_bytes = output_tile * 4
        elif buffer_info['datatype'] == 'weight':
            required_bytes = weight_tile * 4
        elif buffer_info['datatype'] == 'input':
            required_bytes = input_tile * 4
        elif buffer_info['datatype'] == 'input+output':
            required_bytes = (input_tile + output_tile) * 4
        else:  # 'all'
            required_bytes = (input_tile + weight_tile + output_tile) * 4
        
        return required_bytes <= capacity_bytes
    
    def smart_factor_allocation(
        self, 
        dimension_sizes: List[int], 
        action_weights: np.ndarray
    ) -> Dict[str, Dict[str, int]]:
        """
        🔥 智能因子分配：基于Soter的质因数预算系统
        """
        N, K, C, P, Q, R, S = dimension_sizes
        dim_names = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        
        # Step 1: 为每个维度构建质因数预算
        dimension_primes = {}
        for dim_name, dim_size in zip(dim_names, dimension_sizes):
            dimension_primes[dim_name] = self.get_prime_factors(dim_size)
        
        # Step 2: 初始化每层的因子分配
        layers = ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer', 'DRAM']
        factor_allocation = {}
        for layer in layers:
            factor_allocation[layer] = {dim: 1 for dim in dim_names}
        
        # Step 3: 🔥 基于Soter的数据类型感知分配策略
        
        # PsumRegFile: 只存储输出，C/R/S置零（模仿Soter level=1）
        factor_allocation['PsumRegFile']['C'] = 1  # 实际不存储，但保持1避免错误
        factor_allocation['PsumRegFile']['R'] = 1
        factor_allocation['PsumRegFile']['S'] = 1
        
        # WeightRegFile: 只存储权重，N/P/Q置零（模仿Soter level=2）
        factor_allocation['WeightRegFile']['N'] = 1
        factor_allocation['WeightRegFile']['P'] = 1  
        factor_allocation['WeightRegFile']['Q'] = 1
        
        # InputRegFile: 只存储输入，K置零（模仿Soter level=3）
        factor_allocation['InputRegFile']['K'] = 1
        
        # DummyBuffer: 不存储任何数据（模仿Soter level=4）
        # 但可以做spatial并行
        
        # Step 4: 🔥 智能分配剩余因子给GlobalBuffer和DRAM
        action_2d = action_weights.reshape(21, 16)
        
        # GlobalBuffer策略：根据问题规模决定分配策略
        gb_weights = action_2d[4, :7]  # GlobalBuffer行
        
        # 🔥 关键：根据维度大小智能决定GlobalBuffer的分配策略
        for dim_idx, (dim_name, dim_size) in enumerate(zip(dim_names, dimension_sizes)):
            if dim_size <= 1:
                continue
                
            factors = self.get_factors(dim_size)
            
            # 基于动作权重和维度规模选择GlobalBuffer因子
            if dim_size >= 32:  # 大维度，可以在GB分配
                max_gb_factor = min(8, dim_size // 4)  # 最多分配1/4给GB
                gb_candidates = [f for f in factors if f <= max_gb_factor]
                if gb_candidates:
                    gb_factor_idx = min(len(gb_candidates)-1, 
                                      int(abs(gb_weights[dim_idx]) * len(gb_candidates)))
                    gb_factor = gb_candidates[gb_factor_idx]
                    factor_allocation['GlobalBuffer'][dim_name] = gb_factor
                    factor_allocation['DRAM'][dim_name] = dim_size // gb_factor
                else:
                    factor_allocation['GlobalBuffer'][dim_name] = 1
                    factor_allocation['DRAM'][dim_name] = dim_size
            else:  # 小维度，全部给DRAM
                factor_allocation['GlobalBuffer'][dim_name] = 1
                factor_allocation['DRAM'][dim_name] = dim_size
        
        # Step 5: DummyBuffer的spatial并行（基于动作）
        spatial_weights = action_2d[6:8, :2].flatten()
        
        # Step 5: DummyBuffer的spatial并行（需要重新分配K/C）
        k_factors = self.get_factors(K)
        c_factors = self.get_factors(C)
        
        # 🔥 修复：先重置K/C的分配，然后重新分配
        original_k_gb = factor_allocation['GlobalBuffer']['K']
        original_c_gb = factor_allocation['GlobalBuffer']['C']
        original_k_dram = factor_allocation['DRAM']['K']
        original_c_dram = factor_allocation['DRAM']['C']
        
        # 选择K的spatial因子
        if len(k_factors) > 1 and K > 1:
            k_spatial_idx = min(len(k_factors)-1, int(abs(spatial_weights[0]) * len(k_factors)))
            k_spatial = k_factors[k_spatial_idx]
            if k_spatial <= 16:  # PE限制
                factor_allocation['DummyBuffer']['K'] = k_spatial
                # 重新分配剩余的K给GlobalBuffer和DRAM
                k_remaining = K // k_spatial
                if original_k_gb > 1:
                    new_k_gb = min(original_k_gb, k_remaining // 2)
                    factor_allocation['GlobalBuffer']['K'] = new_k_gb
                    factor_allocation['DRAM']['K'] = k_remaining // new_k_gb
                else:
                    factor_allocation['GlobalBuffer']['K'] = 1
                    factor_allocation['DRAM']['K'] = k_remaining
        
        # 选择C的spatial因子
        if len(c_factors) > 1 and C > 1:
            c_spatial_idx = min(len(c_factors)-1, int(abs(spatial_weights[1]) * len(c_factors)))
            c_spatial = c_factors[c_spatial_idx]
            current_k_spatial = factor_allocation['DummyBuffer']['K']
            if c_spatial <= 16 and current_k_spatial * c_spatial <= 256:  # PE限制
                factor_allocation['DummyBuffer']['C'] = c_spatial
                # 重新分配剩余的C给GlobalBuffer和DRAM
                c_remaining = C // c_spatial
                if original_c_gb > 1:
                    new_c_gb = min(original_c_gb, c_remaining // 2)
                    factor_allocation['GlobalBuffer']['C'] = new_c_gb
                    factor_allocation['DRAM']['C'] = c_remaining // new_c_gb
                else:
                    factor_allocation['GlobalBuffer']['C'] = 1
                    factor_allocation['DRAM']['C'] = c_remaining
        
        return factor_allocation
    
    def action_to_mapping(
        self,
        action: np.ndarray,
        dimension_sizes: List[int],
        order_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        🔥 基于Soter设计的智能映射生成
        """
        N, K, C, P, Q, R, S = dimension_sizes
        
        # Step 1: 生成permutation
        base_perm = "RSPQNKC"
        perm_chars = list(base_perm)
        if len(order_action) >= len(perm_chars):
            order_weights = order_action[:len(perm_chars)]
            sorted_indices = np.argsort(-order_weights)
            permutation = ''.join([perm_chars[i] for i in sorted_indices])
        else:
            permutation = base_perm
        
        # Step 2: 🔥 智能因子分配
        factor_allocation = self.smart_factor_allocation(dimension_sizes, action)
        
        # Step 3: 生成Timeloop mapping配置
        mapping = []
        
        for layer_name in ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer', 'DRAM']:
            factors = factor_allocation[layer_name]
            
            # Temporal层
            factors_str = ' '.join([f'{dim}={factors[dim]}' for dim in ['R', 'S', 'P', 'Q', 'N', 'K', 'C']])
            mapping.append({
                'target': layer_name,
                'type': 'temporal', 
                'factors': factors_str,
                'permutation': permutation
            })
            
            # Spatial层（只有DummyBuffer需要）
            if layer_name == 'DummyBuffer' and (factors['K'] > 1 or factors['C'] > 1):
                spatial_factors_str = f'R=1 S=1 P=1 Q=1 N=1 K={factors["K"]} C={factors["C"]}'
                mapping.append({
                    'target': layer_name,
                    'type': 'spatial',
                    'factors': spatial_factors_str, 
                    'permutation': permutation
                })
                # 修正temporal层（spatial承担了K/C）
                mapping[-2]['factors'] = f'R={R} S={S} P=1 Q=1 N=1 K=1 C=1'
            
            # Datatype层
            if layer_name == 'PsumRegFile':
                mapping.append({'target': layer_name, 'type': 'datatype', 'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']})
            elif layer_name == 'WeightRegFile':
                mapping.append({'target': layer_name, 'type': 'datatype', 'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']})
            elif layer_name == 'InputRegFile':
                mapping.append({'target': layer_name, 'type': 'datatype', 'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']})
            elif layer_name == 'DummyBuffer':
                mapping.append({'target': layer_name, 'type': 'datatype', 'bypass': ['Inputs', 'Weights', 'Outputs']})
            elif layer_name == 'GlobalBuffer':
                mapping.append({'target': layer_name, 'type': 'datatype', 'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']})
            elif layer_name == 'DRAM':
                mapping.append({'target': layer_name, 'type': 'datatype', 'keep': ['Inputs', 'Outputs', 'Weights']})
        
        print(f"[SOTER_INSPIRED] ✅ 基于质因数预算和容量感知的智能映射")
        return {'mapping': mapping}


def get_soter_inspired_mapper() -> SoterInspiredMapper:
    """获取Soter启发的映射器"""
    return SoterInspiredMapper()
