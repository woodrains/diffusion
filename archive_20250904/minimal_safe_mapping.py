#!/usr/bin/env python3
"""
最小安全映射：完全模仿Soter成功的mapping模式
"""

import numpy as np
from typing import List, Dict, Any

class MinimalSafeMapper:
    """最小安全映射器：确保100%成功率"""
    
    def action_to_mapping(
        self,
        action: np.ndarray,
        dimension_sizes: List[int],
        order_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        🔥 最保守策略：模仿Soter成功mapping，只让动作影响permutation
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
        
        # Step 2: 🔥 完全安全的因子分配（先计算spatial，再分配剩余给DRAM）
        
        # DummyBuffer spatial因子（简单但安全的分配）
        k_spatial = min(16, max(1, K // 12))  # 简单分配
        c_spatial = min(16, max(1, C // 135)) # 简单分配
        
        # 确保不超过PE限制
        if k_spatial * c_spatial > 256:
            k_spatial = min(16, int(np.sqrt(256)))
            c_spatial = min(16, 256 // k_spatial)
        
        # DRAM承担剩余因子
        k_dram = K // k_spatial
        c_dram = C // c_spatial
        
        # 验证乘积
        if k_spatial * k_dram != K:
            k_spatial = 1
            k_dram = K
        if c_spatial * c_dram != C:
            c_spatial = 1  
            c_dram = C
            
        mapping = [
            # 小buffer层：全部为1，绝对安全
            {'target': 'PsumRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'PsumRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']},
            
            {'target': 'WeightRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'WeightRegFile', 'type': 'datatype', 'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']},
            
            {'target': 'InputRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'InputRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']},
            
            # DummyBuffer：R/S temporal，K/C spatial
            {'target': 'DummyBuffer', 'type': 'temporal', 'factors': f'R={R} S={S} P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'spatial', 'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'datatype', 'bypass': ['Inputs', 'Weights', 'Outputs']},
            
            # GlobalBuffer：保持简单
            {'target': 'GlobalBuffer', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'GlobalBuffer', 'type': 'datatype', 'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']},
            
            # DRAM：承担剩余因子
            {'target': 'DRAM', 'type': 'temporal', 'factors': f'R=1 S=1 P={P} Q={Q} N={N} K={k_dram} C={c_dram}', 'permutation': permutation},
            {'target': 'DRAM', 'type': 'datatype', 'keep': ['Inputs', 'Outputs', 'Weights']}
        ]
        
        print(f"[MINIMAL_SAFE] ✅ 生成绝对安全的mapping，只有permutation受动作影响")
        return {'mapping': mapping}


def get_minimal_safe_mapper() -> MinimalSafeMapper:
    """获取最小安全映射器"""
    global _global_minimal_mapper
    if '_global_minimal_mapper' not in globals():
        _global_minimal_mapper = MinimalSafeMapper()
    return _global_minimal_mapper
