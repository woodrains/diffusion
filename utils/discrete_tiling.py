#!/usr/bin/env python3
"""
离散整型Tiling工具：为硬件映射生成严谨的因子分解组合
"""

import numpy as np
from typing import List, Dict, Tuple
import math

class DiscreteTilingGenerator:
    """离散整型Tiling生成器"""
    
    def __init__(self):
        # Eyeriss架构容量约束 (单位：16bit words)
        self.capacities = {
            'PsumRegFile': 4,      # 4 words = 64 bits
            'WeightRegFile': 48,   # 48 words = 768 bits  
            'InputRegFile': 3,     # 3 words = 48 bits
            'GlobalBuffer': 32768, # 32768 words = 512KB
            'PE_instances': 256    # 256 MAC units
        }
        
        # PE阵列配置（16×16网格）
        self.pe_grid = {'rows': 16, 'cols': 16}
    
    def get_factor_candidates(self, dimension: int, max_factors: int = 20) -> List[int]:
        """获取维度的因子候选集"""
        candidates = []
        
        # 添加小整数因子
        for i in range(1, min(dimension + 1, max_factors)):
            if dimension % i == 0:
                candidates.append(i)
        
        # 添加质因子分解的有用组合
        if dimension > max_factors:
            # 添加一些大因子
            sqrt_dim = int(math.sqrt(dimension))
            for i in range(max(1, sqrt_dim - 5), sqrt_dim + 6):
                if i > 0 and dimension % i == 0:
                    candidates.append(i)
                    if dimension // i not in candidates and dimension // i <= max_factors * 2:
                        candidates.append(dimension // i)
        
        return sorted(list(set(candidates)))
    
    def generate_kc_tiling_combinations(self, K: int, C: int) -> List[Dict[str, Dict[str, int]]]:
        """
        为K和C维度生成三级分解组合：L2(GlobalBuffer) × L1(RegFile) × PE(Spatial)
        """
        combinations = []
        
        k_factors = self.get_factor_candidates(K, max_factors=16)
        c_factors = self.get_factor_candidates(C, max_factors=16)
        
        for k_l2 in k_factors:
            k_remaining = K // k_l2
            for k_l1 in self.get_factor_candidates(k_remaining, max_factors=8):
                k_pe = k_remaining // k_l1
                
                for c_l2 in c_factors:
                    c_remaining = C // c_l2
                    for c_l1 in self.get_factor_candidates(c_remaining, max_factors=8):
                        c_pe = c_remaining // c_l1
                        
                        # 验证PE实例约束
                        if k_pe * c_pe <= self.capacities['PE_instances']:
                            # 验证容量约束
                            if self._check_capacity_constraints(k_l1, c_l1, k_l2, c_l2):
                                combination = {
                                    'K': {'L2': k_l2, 'L1': k_l1, 'PE': k_pe},
                                    'C': {'L2': c_l2, 'L1': c_l1, 'PE': c_pe}
                                }
                                combinations.append(combination)
        
        # 按Utilization潜力排序（更多PE并行 = 更高Util）
        combinations.sort(key=lambda x: x['K']['PE'] * x['C']['PE'], reverse=True)
        
        return combinations[:50]  # 返回前50个最优组合
    
    def _check_capacity_constraints(self, k_l1: int, c_l1: int, k_l2: int, c_l2: int) -> bool:
        """检查容量约束"""
        # WeightRegFile容量检查 (存储K×C的权重tile)
        weight_tile_size = k_l1 * c_l1  # 简化估算，实际还需考虑R×S
        if weight_tile_size > self.capacities['WeightRegFile']:
            return False
        
        # PsumRegFile容量检查 (存储K的部分和tile)  
        psum_tile_size = k_l1  # 简化估算
        if psum_tile_size > self.capacities['PsumRegFile']:
            return False
        
        # InputRegFile容量检查 (存储C的输入tile)
        input_tile_size = c_l1  # 简化估算
        if input_tile_size > self.capacities['InputRegFile']:
            return False
        
        return True
    
    def action_to_tiling_selection(
        self, 
        tile_action: np.ndarray, 
        K: int, 
        C: int
    ) -> Dict[str, Dict[str, int]]:
        """将动作映射到tiling选择"""
        combinations = self.generate_kc_tiling_combinations(K, C)
        
        if len(combinations) == 0:
            # 没有有效组合，返回最简单的分解
            return {
                'K': {'L2': 1, 'L1': 1, 'PE': min(K, 16)},
                'C': {'L2': 1, 'L1': 1, 'PE': min(C, 16)}
            }
        
        # 使用tile_action的前两个值选择K和C的tiling组合
        k_selection_weight = np.clip(tile_action[0], 0.0, 1.0)
        c_selection_weight = np.clip(tile_action[1], 0.0, 1.0)
        
        # 综合权重选择组合
        selection_weights = []
        for comb in combinations:
            # 权重计算：PE并行度 + 动作偏好
            pe_util = (comb['K']['PE'] * comb['C']['PE']) / self.capacities['PE_instances']
            action_affinity = k_selection_weight * (comb['K']['L2'] / K) + c_selection_weight * (comb['C']['L2'] / C)
            weight = 0.7 * pe_util + 0.3 * action_affinity
            selection_weights.append(weight)
        
        # 选择权重最高的组合
        best_idx = np.argmax(selection_weights)
        selected_combination = combinations[best_idx]
        
        pe_util = (selected_combination['K']['PE'] * selected_combination['C']['PE']) / self.capacities['PE_instances']
        print(f"[TILING] 选择组合{best_idx}/{len(combinations)}: "
              f"K({selected_combination['K']['L2']}×{selected_combination['K']['L1']}×{selected_combination['K']['PE']}) "
              f"C({selected_combination['C']['L2']}×{selected_combination['C']['L1']}×{selected_combination['C']['PE']}) "
              f"PE_util={pe_util:.2f}")
        
        return selected_combination
    
    def generate_mapping_with_discrete_tiling(
        self,
        dimension_use: List[int],
        order_action: np.ndarray,
        tile_action: np.ndarray,
        base_permutation: str = "RSPQNKC"
    ) -> Dict:
        """🔥 核心改进：使用离散整型tiling + 学习Soter的分层策略"""
        N, K, C, P, Q, R, S = dimension_use
        
        # 动作驱动的tiling选择
        tiling_config = self.action_to_tiling_selection(tile_action, K, C)
        
        # 动作驱动的permutation
        perm_chars = list(base_permutation)
        if len(order_action) >= len(perm_chars):
            order_weights = order_action[:len(perm_chars)]
            sorted_indices = np.argsort(-order_weights)
            modified_perm = ''.join([perm_chars[i] for i in sorted_indices])
        else:
            modified_perm = base_permutation
        
        # 🔥 学习Soter的分层策略：P/Q分层分配
        # DummyBuffer分配部分P/Q
        dummy_p = max(1, min(P, P // 2))  # P的一半给DummyBuffer
        dummy_q = max(1, min(Q, Q // 2))  # Q的一半给DummyBuffer
        
        # GlobalBuffer分配剩余P/Q的一部分
        remaining_p_after_dummy = P // dummy_p if P % dummy_p == 0 else P
        remaining_q_after_dummy = Q // dummy_q if Q % dummy_q == 0 else Q
        global_p = max(1, min(remaining_p_after_dummy, remaining_p_after_dummy // 2))
        global_q = max(1, min(remaining_q_after_dummy, remaining_q_after_dummy // 2))
        
        # DRAM获得最终剩余
        dram_p = remaining_p_after_dummy // global_p if remaining_p_after_dummy % global_p == 0 else 1
        dram_q = remaining_q_after_dummy // global_q if remaining_q_after_dummy % global_q == 0 else 1
        
        # 构建mapping
        mapping = []
        
        # Layer 1: PsumRegFile - 保守分配
        mapping.extend([
            {'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': modified_perm, 'target': 'PsumRegFile', 'type': 'temporal'},
            {'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs'], 'target': 'PsumRegFile', 'type': 'datatype'}
        ])
        
        # Layer 2: WeightRegFile - K的L1级
        k_l1 = tiling_config['K']['L1']
        mapping.extend([
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_l1} C=1', 'permutation': modified_perm, 'target': 'WeightRegFile', 'type': 'temporal'},
            {'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights'], 'target': 'WeightRegFile', 'type': 'datatype'}
        ])
        
        # Layer 3: InputRegFile - C的L1级
        c_l1 = tiling_config['C']['L1']
        mapping.extend([
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K=1 C={c_l1}', 'permutation': modified_perm, 'target': 'InputRegFile', 'type': 'temporal'},
            {'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs'], 'target': 'InputRegFile', 'type': 'datatype'}
        ])
        
        # Layer 4: DummyBuffer - 学习Soter策略
        k_pe = min(tiling_config['K']['PE'], 16)
        c_pe = min(tiling_config['C']['PE'], 16)
        mapping.extend([
            {'factors': f'R={R} S={S} P={dummy_p} Q={dummy_q} N=1 K=1 C=1', 'permutation': modified_perm, 'target': 'DummyBuffer', 'type': 'temporal'},
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_pe} C={c_pe}', 'permutation': modified_perm, 'target': 'DummyBuffer', 'type': 'spatial'},
            {'bypass': ['Inputs', 'Weights', 'Outputs'], 'target': 'DummyBuffer', 'type': 'datatype'}
        ])
        
        # Layer 5: GlobalBuffer - 剩余P/Q + K/C的L2级
        k_l2 = tiling_config['K']['L2']
        c_l2 = tiling_config['C']['L2']
        mapping.extend([
            {'factors': f'R=1 S=1 P={global_p} Q={global_q} N=1 K={k_l2} C={c_l2}', 'permutation': modified_perm, 'target': 'GlobalBuffer', 'type': 'temporal'},
            {'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs'], 'target': 'GlobalBuffer', 'type': 'datatype'}
        ])
        
        # Layer 6: DRAM - 最终剩余因子
        k_dram = K // (k_l1 * k_l2 * k_pe)
        c_dram = C // (c_l1 * c_l2 * c_pe)
        mapping.extend([
            {'factors': f'R=1 S=1 P={dram_p} Q={dram_q} N={N} K={k_dram} C={c_dram}', 'permutation': modified_perm, 'target': 'DRAM', 'type': 'temporal'},
            {'keep': ['Inputs', 'Outputs', 'Weights'], 'target': 'DRAM', 'type': 'datatype'}
        ])
        
        # 验证因子乘积
        total_k = k_l1 * k_l2 * k_pe * k_dram
        total_c = c_l1 * c_l2 * c_pe * c_dram
        total_p = dummy_p * global_p * dram_p
        total_q = dummy_q * global_q * dram_q
        
        print(f"[TILING] 分层分配: DummyBuffer(P{dummy_p}Q{dummy_q}) GlobalBuffer(P{global_p}Q{global_q}) DRAM(P{dram_p}Q{dram_q})")
        print(f"[TILING] 因子验证: K={total_k}(期望{K}), C={total_c}(期望{C}), P={total_p}(期望{P}), Q={total_q}(期望{Q})")
        print(f"[TILING] PE利用率: {k_pe * c_pe}/256 = {(k_pe * c_pe)/256:.3f}")
        
        if total_k != K or total_c != C or total_p != P or total_q != Q:
            print(f"[TILING] 错误：因子乘积不匹配")
            raise ValueError(f"Tiling因子乘积验证失败")
        
        return {'mapping': mapping}


def get_discrete_tiling_generator() -> DiscreteTilingGenerator:
    """获取全局离散tiling生成器实例"""
    global _global_tiling_generator
    if '_global_tiling_generator' not in globals():
        _global_tiling_generator = DiscreteTilingGenerator()
    return _global_tiling_generator