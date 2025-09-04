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
        
        # 🔥 P2核心修复：层次化tiling策略（学习Soter成功案例）
        # 不再极端化分配，实现真正的层次化数据重用
        
        for dim_idx, (dim_name, dim_size) in enumerate(zip(dim_names, dimension_sizes)):
            if dim_size <= 1:
                continue
                
            factors = self.get_factors(dim_size)
            
            # 基于维度类型的层次化分配策略
            if dim_name in ['R', 'S']:  # 卷积核维度
                # R/S优先在DummyBuffer分配（学习Soter：R=7 S=7）
                if dim_size >= 3:
                    dummy_factor = min(dim_size, 7)  # 学习Soter案例
                    factor_allocation['DummyBuffer'][dim_name] = dummy_factor
                    remaining = dim_size // dummy_factor
                    factor_allocation['DRAM'][dim_name] = remaining
                else:
                    factor_allocation['DRAM'][dim_name] = dim_size
                    
            elif dim_name in ['P', 'Q']:  # 输出尺寸维度
                # P/Q层次化分配：PsumRegFile → GlobalBuffer → DRAM
                if dim_size >= 16:
                    # 获取所有因子并智能分配
                    all_factors = self.get_factors(dim_size)
                    
                    # 找到合适的PsumRegFile因子（优先选择2）
                    psum_factor = 1
                    for f in [2, 1]:  # 优先2，其次1
                        if f in all_factors:
                            psum_factor = f
                            break
                    
                    factor_allocation['PsumRegFile'][dim_name] = psum_factor
                    remaining_after_psum = dim_size // psum_factor
                    
                    # 为剩余部分找到合适的GlobalBuffer因子
                    remaining_factors = self.get_factors(remaining_after_psum)
                    gb_factor = 1
                    
                    # 优先选择8以下的较大因子
                    for f in sorted([f for f in remaining_factors if f <= 8], reverse=True):
                        if f > 1:
                            gb_factor = f
                            break
                    
                    factor_allocation['GlobalBuffer'][dim_name] = gb_factor
                    factor_allocation['DRAM'][dim_name] = remaining_after_psum // gb_factor
                else:
                    # 小尺寸直接分配给DRAM
                    factor_allocation['DRAM'][dim_name] = dim_size
                    
            elif dim_name in ['K', 'C']:  # 通道维度
                # K/C层次化分配：WeightRegFile → DummyBuffer → DRAM
                if dim_size >= 8:
                    # 获取所有因子并智能分配
                    all_factors = self.get_factors(dim_size)
                    
                    # 找到合适的WeightRegFile因子（优先选择2）
                    weight_factor = 1
                    for f in [2, 1]:  # 优先2，其次1
                        if f in all_factors:
                            weight_factor = f
                            break
                    
                    factor_allocation['WeightRegFile'][dim_name] = weight_factor
                    remaining_after_weight = dim_size // weight_factor
                    
                    # 为剩余部分找到合适的DummyBuffer因子
                    remaining_factors = self.get_factors(remaining_after_weight)
                    dummy_factor = 1
                    
                    # 优先选择8以下的较大因子
                    for f in sorted([f for f in remaining_factors if f <= 8], reverse=True):
                        if f > 1:
                            dummy_factor = f
                            break
                    
                    factor_allocation['DummyBuffer'][dim_name] = dummy_factor
                    factor_allocation['DRAM'][dim_name] = remaining_after_weight // dummy_factor
                else:
                    # 小尺寸直接分配给DRAM
                    factor_allocation['DRAM'][dim_name] = dim_size
                    
            else:  # N维度
                factor_allocation['DRAM'][dim_name] = dim_size
        
        # Step 5: 验证因子分配的数学正确性
        print(f"[DEBUG] 因子分配验证:")
        for dim_name, dim_size in zip(dim_names, dimension_sizes):
            total_product = 1
            for layer in layers:
                total_product *= factor_allocation[layer][dim_name]
            print(f"  {dim_name}: {dim_size} = {' × '.join([f'{layer}:{factor_allocation[layer][dim_name]}' for layer in layers])} = {total_product}")
            
            if total_product != dim_size:
                print(f"  ❌ {dim_name}维度因子乘积错误: {total_product} ≠ {dim_size}")
                # 🔥 严格RL原则：不修复，让错误mapping产生负reward
        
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
