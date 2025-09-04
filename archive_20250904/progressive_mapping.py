#!/usr/bin/env python3
"""
渐进式映射：在保证成功率的基础上，逐步增强动作影响力
"""

import numpy as np
from typing import List, Dict, Any

class ProgressiveMapper:
    """渐进式映射器：逐步从安全映射向高利用率映射演进"""
    
    def __init__(self, aggressiveness: float = 0.1):
        """
        Args:
            aggressiveness: 激进程度 [0.0, 1.0]
                0.0 = 完全安全（只影响permutation）
                1.0 = 完全激进（动作控制所有因子）
        """
        self.aggressiveness = aggressiveness
        
    def action_to_mapping(
        self,
        action: np.ndarray,
        dimension_sizes: List[int],
        order_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        🔥 渐进式策略：根据aggressiveness逐步增强动作影响
        """
        N, K, C, P, Q, R, S = dimension_sizes
        
        # Step 1: 动作 → permutation（始终受影响）
        base_perm = "RSPQNKC"
        perm_chars = list(base_perm)
        if len(order_action) >= len(perm_chars):
            order_weights = order_action[:len(perm_chars)]
            sorted_indices = np.argsort(-order_weights)
            permutation = ''.join([perm_chars[i] for i in sorted_indices])
        else:
            permutation = base_perm
        
        # Step 2: 根据aggressiveness决定因子分配策略
        if self.aggressiveness < 0.3:
            # 保守模式：只有spatial稍微受动作影响
            mapping = self._conservative_mapping(dimension_sizes, permutation, action)
        elif self.aggressiveness < 0.7:
            # 中等模式：GlobalBuffer开始受动作影响
            mapping = self._moderate_mapping(dimension_sizes, permutation, action)
        else:
            # 激进模式：更多层受动作影响
            mapping = self._aggressive_mapping(dimension_sizes, permutation, action)
        
        print(f"[PROGRESSIVE] 激进度={self.aggressiveness:.1f}, 生成mapping")
        return {'mapping': mapping}
    
    def _conservative_mapping(self, dimension_sizes: List[int], permutation: str, action: np.ndarray) -> List[Dict]:
        """保守映射：只有spatial稍微受影响"""
        N, K, C, P, Q, R, S = dimension_sizes
        
        # spatial因子受动作轻微影响
        action_2d = action.reshape(21, 16)
        spatial_weights = action_2d[6:8, :2].flatten()
        
        # 基础spatial因子
        base_k_spatial = max(1, min(16, K // 12))
        base_c_spatial = max(1, min(16, C // 135))
        
        # 动作微调（±20%）
        k_adjust = 1.0 + spatial_weights[0] * 0.2
        c_adjust = 1.0 + spatial_weights[1] * 0.2
        
        k_spatial = max(1, min(16, int(base_k_spatial * k_adjust)))
        c_spatial = max(1, min(16, int(base_c_spatial * c_adjust)))
        
        # 确保PE限制
        if k_spatial * c_spatial > 256:
            k_spatial = min(16, int(np.sqrt(256)))
            c_spatial = min(16, 256 // k_spatial)
        
        # 确保因子乘积正确
        k_dram = K // k_spatial
        c_dram = C // c_spatial
        
        if k_spatial * k_dram != K:
            k_spatial = 1
            k_dram = K
        if c_spatial * c_dram != C:
            c_spatial = 1
            c_dram = C
        
        return [
            {'target': 'PsumRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'PsumRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']},
            
            {'target': 'WeightRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'WeightRegFile', 'type': 'datatype', 'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']},
            
            {'target': 'InputRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'InputRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']},
            
            {'target': 'DummyBuffer', 'type': 'temporal', 'factors': f'R={R} S={S} P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'spatial', 'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'datatype', 'bypass': ['Inputs', 'Weights', 'Outputs']},
            
            {'target': 'GlobalBuffer', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'GlobalBuffer', 'type': 'datatype', 'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']},
            
            {'target': 'DRAM', 'type': 'temporal', 'factors': f'R=1 S=1 P={P} Q={Q} N={N} K={k_dram} C={c_dram}', 'permutation': permutation},
            {'target': 'DRAM', 'type': 'datatype', 'keep': ['Inputs', 'Outputs', 'Weights']}
        ]
    
    def _moderate_mapping(self, dimension_sizes: List[int], permutation: str, action: np.ndarray) -> List[Dict]:
        """中等映射：GlobalBuffer的temporal因子也受动作影响"""
        N, K, C, P, Q, R, S = dimension_sizes
        
        # 基础spatial分配
        action_2d = action.reshape(21, 16)
        spatial_weights = action_2d[6:8, :2].flatten()
        
        k_spatial = max(1, min(8, K // 24))  # 更保守的spatial
        c_spatial = max(1, min(8, C // 270))
        
        # 🔥 新增：GlobalBuffer的temporal因子受动作影响
        gb_weights = action_2d[4, :7]  # GlobalBuffer权重
        
        # P/Q可以在GlobalBuffer做一些temporal tiling
        p_gb = max(1, min(P, int(abs(gb_weights[2]) * 3) + 1))  # P维度
        q_gb = max(1, min(Q, int(abs(gb_weights[3]) * 3) + 1))  # Q维度
        
        # 确保因子乘积正确
        k_dram = K // k_spatial
        c_dram = C // c_spatial
        p_dram = P // p_gb
        q_dram = Q // q_gb
        
        # 验证乘积
        if k_spatial * k_dram != K:
            k_spatial = 1
            k_dram = K
        if c_spatial * c_dram != C:
            c_spatial = 1
            c_dram = C
        if p_gb * p_dram != P:
            p_gb = 1
            p_dram = P
        if q_gb * q_dram != Q:
            q_gb = 1
            q_dram = Q
        
        return [
            {'target': 'PsumRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'PsumRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']},
            
            {'target': 'WeightRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'WeightRegFile', 'type': 'datatype', 'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']},
            
            {'target': 'InputRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'InputRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']},
            
            {'target': 'DummyBuffer', 'type': 'temporal', 'factors': f'R={R} S={S} P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'spatial', 'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'datatype', 'bypass': ['Inputs', 'Weights', 'Outputs']},
            
            # 🔥 新增：GlobalBuffer的temporal受动作影响
            {'target': 'GlobalBuffer', 'type': 'temporal', 'factors': f'R=1 S=1 P={p_gb} Q={q_gb} N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'GlobalBuffer', 'type': 'datatype', 'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']},
            
            {'target': 'DRAM', 'type': 'temporal', 'factors': f'R=1 S=1 P={p_dram} Q={q_dram} N={N} K={k_dram} C={c_dram}', 'permutation': permutation},
            {'target': 'DRAM', 'type': 'datatype', 'keep': ['Inputs', 'Outputs', 'Weights']}
        ]
    
    def _aggressive_mapping(self, dimension_sizes: List[int], permutation: str, action: np.ndarray) -> List[Dict]:
        """激进映射：更多层受动作影响，包括K/C的L1 temporal tiling"""
        N, K, C, P, Q, R, S = dimension_sizes
        
        action_2d = action.reshape(21, 16)
        
        # 🔥 激进模式：让K/C在多个层都受动作影响
        
        # DummyBuffer spatial (更激进)
        spatial_weights = action_2d[6:8, :2].flatten()
        k_spatial = max(1, min(16, int((abs(spatial_weights[0]) + 0.1) * 8)))
        c_spatial = max(1, min(16, int((abs(spatial_weights[1]) + 0.1) * 8)))
        
        # PE限制检查
        if k_spatial * c_spatial > 256:
            k_spatial = min(16, int(np.sqrt(256)))
            c_spatial = min(16, 256 // k_spatial)
        
        # GlobalBuffer temporal (P/Q/K/C都受影响)
        gb_weights = action_2d[4, :7]
        p_gb = max(1, min(P, int(abs(gb_weights[2]) * 4) + 1))
        q_gb = max(1, min(Q, int(abs(gb_weights[3]) * 4) + 1))
        k_gb = max(1, min(4, int(abs(gb_weights[5]) * 3) + 1))  # K在GB也有因子
        c_gb = max(1, min(4, int(abs(gb_weights[6]) * 3) + 1))  # C在GB也有因子
        
        # 计算剩余给DRAM的因子
        k_remaining = K // (k_spatial * k_gb)
        c_remaining = C // (c_spatial * c_gb)
        p_dram = P // p_gb
        q_dram = Q // q_gb
        
        # 验证乘积并修复
        if k_spatial * k_gb * k_remaining != K:
            k_gb = 1
            k_remaining = K // k_spatial
        if c_spatial * c_gb * c_remaining != C:
            c_gb = 1
            c_remaining = C // c_spatial
        if p_gb * p_dram != P:
            p_gb = 1
            p_dram = P
        if q_gb * q_dram != Q:
            q_gb = 1
            q_dram = Q
        
        return [
            {'target': 'PsumRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'PsumRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs']},
            
            {'target': 'WeightRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'WeightRegFile', 'type': 'datatype', 'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights']},
            
            {'target': 'InputRegFile', 'type': 'temporal', 'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'InputRegFile', 'type': 'datatype', 'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs']},
            
            # DummyBuffer: 更激进的spatial
            {'target': 'DummyBuffer', 'type': 'temporal', 'factors': f'R={R} S={S} P=1 Q=1 N=1 K=1 C=1', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'spatial', 'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}', 'permutation': permutation},
            {'target': 'DummyBuffer', 'type': 'datatype', 'bypass': ['Inputs', 'Weights', 'Outputs']},
            
            # GlobalBuffer: K/C也受动作影响
            {'target': 'GlobalBuffer', 'type': 'temporal', 'factors': f'R=1 S=1 P={p_gb} Q={q_gb} N=1 K={k_gb} C={c_gb}', 'permutation': permutation},
            {'target': 'GlobalBuffer', 'type': 'datatype', 'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs']},
            
            # DRAM: 承担所有剩余因子
            {'target': 'DRAM', 'type': 'temporal', 'factors': f'R=1 S=1 P={p_dram} Q={q_dram} N={N} K={k_remaining} C={c_remaining}', 'permutation': permutation},
            {'target': 'DRAM', 'type': 'datatype', 'keep': ['Inputs', 'Outputs', 'Weights']}
        ]


def get_progressive_mapper(aggressiveness: float = 0.1) -> ProgressiveMapper:
    """获取渐进式映射器"""
    return ProgressiveMapper(aggressiveness)
