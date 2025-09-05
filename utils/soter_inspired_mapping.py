#!/usr/bin/env python3
"""
基于Soter设计思路的智能action-to-mapping函数
核心思路：质因数预算系统 + 层次化容量感知 + 数据类型感知
"""

import numpy as np
import math
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional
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
        🔥 智能因子分配（严格可行版）：
        按层级顺序为每个维度分配因子，要求：
        1) 每层分配的因子必须整除该维度的“剩余值”；
        2) 层内选择尽量小/保守的因子以满足容量；
        3) 最终在DRAM层放置所有剩余因子；
        从而保证 ∏(各层因子) == 维度原始大小（严格可行）。
        """
        N, K, C, P, Q, R, S = dimension_sizes
        dim_names = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        layers = ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer', 'DRAM']

        # 初始化全部为1
        factor_allocation: Dict[str, Dict[str, int]] = {layer: {d: 1 for d in dim_names} for layer in layers}

        # 基于动作构造一些偏好（不作为硬约束，仅作排序参考）
        aw = action_weights.reshape(21, 16) if action_weights.size >= 21*16 else action_weights.reshape(1, -1)

        # 为每个维度独立进行“可除尽”的层次化分解
        for dim_idx, (dim_name, dim_size) in enumerate(zip(dim_names, dimension_sizes)):
            remaining = max(1, int(dim_size))
            if remaining == 1:
                # 所有层都是1，无需分解
                continue

            # 计算所有因子并按从小到大排序（小因子更保守，有助于满足容量）
            all_divs = self.get_factors(remaining)
            # 去除0/负等不合理值
            all_divs = [d for d in all_divs if d >= 1]

            # 针对不同层定义“候选上限”，确保容量保守：
            # - PsumRegFile: 只对输出(N,K,P,Q)生效，且尽量<=2
            # - WeightRegFile: 主要K/C/R/S，尽量<=8
            # - InputRegFile: 主要输入相关，尽量<=2
            # - DummyBuffer: 作为空间/中间分块，尽量<=8（空间拆分在后续spatial中处理）
            # - GlobalBuffer: 适中，尽量<=8
            # - DRAM: 剩余全部
            def choose_divisor(preferred_max: int) -> int:
                # 选择不超过preferred_max且能整除remaining的最大因子
                candidates = [d for d in all_divs if d <= preferred_max and remaining % d == 0]
                return max(candidates) if candidates else 1

            # 逐层选择（除了DRAM）
            # PsumRegFile
            if dim_name in ['N', 'K', 'P', 'Q']:
                chosen = choose_divisor(2)
            else:
                chosen = 1
            factor_allocation['PsumRegFile'][dim_name] = chosen
            remaining //= chosen
            if remaining == 1:
                factor_allocation['DRAM'][dim_name] = 1
                continue
            all_divs = self.get_factors(remaining)

            # WeightRegFile
            if dim_name in ['K', 'C', 'R', 'S']:
                chosen = choose_divisor(8)
            else:
                chosen = 1
            factor_allocation['WeightRegFile'][dim_name] = chosen
            remaining //= chosen
            if remaining == 1:
                factor_allocation['DRAM'][dim_name] = 1
                continue
            all_divs = self.get_factors(remaining)

            # InputRegFile
            if dim_name in ['N', 'C', 'P', 'Q']:
                chosen = choose_divisor(2)
            else:
                chosen = 1
            factor_allocation['InputRegFile'][dim_name] = chosen
            remaining //= chosen
            if remaining == 1:
                factor_allocation['DRAM'][dim_name] = 1
                continue
            all_divs = self.get_factors(remaining)

            # DummyBuffer（后续会进行空间拆分，这里保守给一个可除尽的因子）
            chosen = choose_divisor(8)
            factor_allocation['DummyBuffer'][dim_name] = chosen
            remaining //= chosen
            if remaining == 1:
                factor_allocation['DRAM'][dim_name] = 1
                continue
            all_divs = self.get_factors(remaining)

            # GlobalBuffer
            chosen = choose_divisor(8)
            factor_allocation['GlobalBuffer'][dim_name] = chosen
            remaining //= chosen

            # DRAM放置全部剩余，确保乘积严格等于原始大小
            factor_allocation['DRAM'][dim_name] = max(1, remaining)

        # 最终快速自检：严格乘积等式
        for dim_name, dim_size in zip(dim_names, dimension_sizes):
            total_product = 1
            for layer in layers:
                total_product *= factor_allocation[layer][dim_name]
            if total_product != dim_size:
                # 若出现不等式（极少），强制将差额并入DRAM（保证可行）
                if dim_size % total_product == 0:
                    scale = dim_size // total_product
                    factor_allocation['DRAM'][dim_name] *= scale
                else:
                    # 回退策略：将前五层置1，把全部放到DRAM
                    for l in layers[:-1]:
                        factor_allocation[l][dim_name] = 1
                    factor_allocation['DRAM'][dim_name] = dim_size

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
            
            # P2增强：动作驱动的精细空间并行策略
            spatial_factors = self._generate_action_driven_spatial_factors(
                layer_name, factors, action, dimension_sizes
            )
            
            if spatial_factors:
                mapping.append({
                    'target': layer_name,
                    'type': 'spatial',
                    'factors': spatial_factors['factors_str'],
                    'permutation': permutation
                })
                # 修正temporal层（减去spatial承担的因子）
                mapping[-2]['factors'] = spatial_factors['adjusted_temporal_str']
            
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
    
    def _generate_action_driven_spatial_factors(
        self, 
        layer_name: str, 
        factors: Dict[str, int], 
        action: np.ndarray, 
        dimension_sizes: List[int]
    ) -> Optional[Dict[str, str]]:
        """
        P2增强：基于动作权重和Soter案例生成空间并行因子
        """
        N, K, C, P, Q, R, S = dimension_sizes
        
        # 从action中提取空间权重（使用action的后半部分）
        action_len = len(action)
        spatial_weights = action[action_len//2:action_len//2+7] if action_len >= 14 else action[:7]
        
        if layer_name == 'DummyBuffer':
            # DummyBuffer: 主要承担K/C空间并行（学习Soter案例：K=8, C=1）
            k_candidates = self.get_factors(factors['K'])
            c_candidates = self.get_factors(factors['C'])
            
            # 基于动作权重选择K的空间因子
            k_weight = abs(spatial_weights[5]) if len(spatial_weights) > 5 else 0.5  # K维度
            k_idx = int(k_weight * len(k_candidates))
            spatial_k = k_candidates[min(k_idx, len(k_candidates)-1)]
            spatial_k = min(spatial_k, 16)  # PE限制
            
            # C保持保守（学习Soter：C=1）
            spatial_c = 1
            
            if spatial_k > 1 or spatial_c > 1:
                temporal_k = max(1, factors['K'] // spatial_k)
                temporal_c = max(1, factors['C'] // spatial_c)
                
                return {
                    'factors_str': f'R=1 S=1 P=1 Q=1 N=1 K={spatial_k} C={spatial_c}',
                    'adjusted_temporal_str': f'R={factors["R"]} S={factors["S"]} P={factors["P"]} Q={factors["Q"]} N={factors["N"]} K={temporal_k} C={temporal_c}'
                }
        
        elif layer_name == 'GlobalBuffer':
            # GlobalBuffer: 主要承担P/Q空间并行（学习Soter案例：P=2, Q=8）
            p_candidates = self.get_factors(factors['P'])
            q_candidates = self.get_factors(factors['Q'])
            
            # 基于动作权重选择P/Q的空间因子
            p_weight = abs(spatial_weights[2]) if len(spatial_weights) > 2 else 0.3  # P维度
            q_weight = abs(spatial_weights[3]) if len(spatial_weights) > 3 else 0.7  # Q维度
            
            p_idx = int(p_weight * len(p_candidates))
            q_idx = int(q_weight * len(q_candidates))
            
            spatial_p = p_candidates[min(p_idx, len(p_candidates)-1)]
            spatial_q = q_candidates[min(q_idx, len(q_candidates)-1)]
            
            # 限制空间因子（基于Soter案例）
            spatial_p = min(spatial_p, 8)
            spatial_q = min(spatial_q, 8)
            
            if spatial_p > 1 or spatial_q > 1:
                temporal_p = max(1, factors['P'] // spatial_p)
                temporal_q = max(1, factors['Q'] // spatial_q)
                
                return {
                    'factors_str': f'R=1 S=1 P={spatial_p} Q={spatial_q} N=1 K=1 C=1',
                    'adjusted_temporal_str': f'R={factors["R"]} S={factors["S"]} P={temporal_p} Q={temporal_q} N={factors["N"]} K={factors["K"]} C={factors["C"]}'
                }
        
        return None


def get_soter_inspired_mapper() -> SoterInspiredMapper:
    """获取Soter启发的映射器"""
    return SoterInspiredMapper()
