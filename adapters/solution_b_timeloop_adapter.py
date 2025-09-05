"""
方案B到Timeloop的适配器
将方案B策略的输出转换为Timeloop可用的配置文件
"""

import torch
import numpy as np
import yaml
import os
from typing import Dict, Any, List, Tuple
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.solution_b_policy import SolutionBPolicy
from runner.timeloop_runner import TimeloopRunner, CachedTimeloopRunner
from reward.reward_fn import get_reward_function
from utils.prime_registry import get_prime_registry
from utils.soter_inspired_mapping import get_soter_inspired_mapper
from models.factor_tensor_representation import FactorTensorRepresentation
from models.feasibility_projector import FeasibilityProjector


class SolutionBTimeloopAdapter:
    """
    方案B策略输出到Timeloop配置的适配器
    
    核心功能：
    1. 阶段1：将336维动作转换为完整的mapping配置
    2. 阶段2：根据index+delta生成增量式mapping配置
    """
    
    def __init__(self, device: str = "cuda:0", enable_pmdp: bool = True):
        self.device = device
        self.enable_pmdp = enable_pmdp
        
        # 使用统一的素因子注册表
        self.prime_registry = get_prime_registry()
        self.prime_factors = self.prime_registry.get_primes()[:7]  # 取前7个
        
        # PMDP组件初始化
        if self.enable_pmdp:
            self.factor_repr = FactorTensorRepresentation(device=device)
            self.feasibility_projector = FeasibilityProjector(device=device)
            print(f"[PMDP] SolutionBTimeloopAdapter启用硬约束投影")
        else:
            self.factor_repr = None
            self.feasibility_projector = None
            print(f"[PMDP] SolutionBTimeloopAdapter使用传统软映射")
        
        # mapping维度配置 (基于实际的eyeriss配置)
        self.mapping_dims = {
            'order': 21,      # 顺序维度 (21层)
            'parallel': 21,   # 并行维度 (21层)
            'tile': 21 * 7,   # 分块维度 (21层 × 7素因子) = 147
            'sp_tile': 21 * 7 # 空间分块维度 (21层 × 7素因子) = 147
        }
        # 总计: 21 + 21 + 147 + 147 = 336
        
        self.total_action_dim = sum(self.mapping_dims.values())  # 应该等于336
        assert self.total_action_dim == 336, f"总维度不匹配: {self.total_action_dim} != 336"
    
    def convert_phase1_action_to_mapping(
        self, 
        action: torch.Tensor,
        arch_path: str,
        problem_path: str,
        output_dir: str,
        problem_sizes: Dict[str, int] = None
    ) -> str:
        """
        阶段1：将336维动作转换为完整mapping配置
        
        Args:
            action: (336,) 动作向量
            arch_path: 架构配置文件路径
            problem_path: 问题配置文件路径  
            output_dir: 输出目录
            problem_sizes: 可选的问题维度大小，如果提供则直接使用
            
        Returns:
            生成的mapping.yaml文件路径
        """
        # 获取问题维度信息
        if problem_sizes is None:
            # 尝试从配置文件中读取
            try:
                # 首先尝试YAML格式
                with open(problem_path, 'r') as f:
                    problem_config = yaml.safe_load(f)
                problem_dims = problem_config['problem']['instance']
                problem_sizes = {
                    'N': problem_dims.get('N', 1),
                    'K': problem_dims.get('K', 1), 
                    'C': problem_dims.get('C', 1),
                    'P': problem_dims.get('P', 1),
                    'Q': problem_dims.get('Q', 1),
                    'R': problem_dims.get('R', 1),
                    'S': problem_dims.get('S', 1)
                }
            except (yaml.YAMLError, TypeError, KeyError):
                # 如果YAML解析失败，尝试从CFG格式中提取
                import re
                with open(problem_path, 'r') as f:
                    cfg_content = f.read()
                
                # 使用正则表达式提取维度值
                problem_sizes = {}
                for dim in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']:
                    match = re.search(rf'{dim}\s*=\s*(\d+)', cfg_content)
                    if match:
                        problem_sizes[dim] = int(match.group(1))
                    else:
                        problem_sizes[dim] = 1
        
        print(f"[DEBUG] Problem dimensions: {problem_sizes}")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        if self.enable_pmdp:
            # PMDP路径：使用硬约束投影生成合法映射
            mapping_config = self._generate_pmdp_mapping(action, problem_sizes, arch_path, problem_path)
            print(f"[PMDP] 使用硬约束投影生成mapping")
        else:
            # 传统路径：使用软映射
            action_np = action.detach().cpu().numpy()
            
            # 分解动作向量
            dims = self.mapping_dims
            start_idx = 0
            
            order_action = action_np[start_idx:start_idx + dims['order']]
            start_idx += dims['order']
            
            parallel_action = action_np[start_idx:start_idx + dims['parallel']]
            start_idx += dims['parallel']
            
            tile_action = action_np[start_idx:start_idx + dims['tile']]
            start_idx += dims['tile']
            
            sp_tile_action = action_np[start_idx:start_idx + dims['sp_tile']]
            
            mapping_config = self._create_mapping_config(
                order_action, parallel_action, tile_action, sp_tile_action,
                arch_path, problem_path
            )
            print(f"[传统] 使用软映射生成mapping")
        
        # 保存mapping文件（YAML格式）
        mapping_path = os.path.join(output_dir, "map.yaml")  # 使用YAML格式
        
        # 直接保存YAML格式的映射配置
        with open(mapping_path, 'w') as f:
            yaml.dump(mapping_config, f, default_flow_style=False)
        
        return mapping_path
    
    def _convert_mapping_to_cfg(self, mapping_config: Dict[str, Any]) -> str:
        """
        将YAML格式的映射配置转换为CFG格式
        
        Args:
            mapping_config: YAML格式的映射配置
            
        Returns:
            CFG格式的映射配置字符串
        """
        cfg_lines = ["mapping = ("]
        
        # 处理mapspace格式或mapping格式
        if 'mapspace' in mapping_config:
            mapping_list = mapping_config['mapspace'].get('constraints', [])
        else:
            mapping_list = mapping_config.get('mapping', [])
        
        for i, mapping_item in enumerate(mapping_list):
            cfg_lines.append("  {")
            
            # 添加target
            if 'target' in mapping_item:
                # 直接使用target名称，不转换为数字索引
                cfg_lines.append(f'    target = "{mapping_item["target"]}";')

            
            # 添加type
            if 'type' in mapping_item:
                cfg_lines.append(f'    type = "{mapping_item["type"]}";')
            
            # 添加factors
            if 'factors' in mapping_item:
                factors = mapping_item['factors']
                # 转换factors格式：从 'R=1 S=1 P=1...' 到 'R1 S1 P1...'
                factors_formatted = factors.replace('=', '').replace(' ', ' ')
                cfg_lines.append(f'    factors = "{factors_formatted}";')
            
            # 添加permutation
            if 'permutation' in mapping_item:
                cfg_lines.append(f'    permutation = "{mapping_item["permutation"]}";')
            
            # 添加keep
            if 'keep' in mapping_item:
                keep_list = ', '.join([f'"{item}"' for item in mapping_item['keep']])
                cfg_lines.append(f'    keep = [ {keep_list} ];')
            
            # 添加bypass
            if 'bypass' in mapping_item:
                bypass_list = ', '.join([f'"{item}"' for item in mapping_item['bypass']])
                cfg_lines.append(f'    bypass = [ {bypass_list} ];')
            
            # 添加split（如果存在）
            if 'split' in mapping_item:
                cfg_lines.append(f'    split = {mapping_item["split"]};')
            
            # 结束当前映射项
            if i < len(mapping_list) - 1:
                cfg_lines.append("  }, ")
            else:
                cfg_lines.append("  }")
        
        cfg_lines.append(");")
        
        return "\n".join(cfg_lines)
    
    def _generate_pmdp_mapping(
        self,
        action: torch.Tensor,
        problem_sizes: Dict[str, int],
        arch_path: str,
        problem_path: str
    ) -> Dict[str, Any]:
        """
        PMDP路径：从动作生成硬约束满足的mapping配置
        
        Args:
            action: (336,) 动作向量
            problem_sizes: 问题维度大小
            arch_path: 架构配置文件路径
            problem_path: 问题配置文件路径
            
        Returns:
            mapping配置字典
        """
        # 1. 硬投影确保约束满足
        projected_action, projection_info = self.feasibility_projector(
            action, problem_sizes, projection_mode="hard"
        )
        
        print(f"[PMDP] 投影信息: {projection_info}")
        
        # 2. 转换为因子张量
        factor_tensor = self.factor_repr.action_to_factor_tensor(projected_action, problem_sizes)
        
        # 3. 离散化为整数素因子计数
        prime_counts = self.factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
        
        # 4. 验证约束满足
        validation_results = self.factor_repr.validate_factor_allocation(prime_counts, problem_sizes)
        print(f"[PMDP] 约束验证: {validation_results}")
        
        # 5. 构建Timeloop映射配置
        print(f"[DEBUG] 即将调用build_mapping_from_exponents")
        mapping_config = self.factor_repr.build_mapping_from_exponents(prime_counts, problem_sizes)
        print(f"[DEBUG] build_mapping_from_exponents返回: {type(mapping_config)}")
        
        return mapping_config
    
    def _generate_valid_mapping_for_dimensions(self, dimension_use: list) -> dict:
        """基于实际维度动态生成有效mapping，确保因子乘积精确匹配"""
        dim_notes = ['N','K','C','P','Q','R','S']
        dim_values = {note: val for note, val in zip(dim_notes, dimension_use)}
        
        print(f"[DEBUG] 生成mapping，维度: {dim_values}")
        
        # 动态计算因子分配
        N, K, C, P, Q, R, S = dimension_use
        
        mapping = []
        
        # 层1: PsumRegFile temporal - 保持最小因子避免容量溢出
        mapping.extend([
            {'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'PsumRegFile', 'type': 'temporal'},
            {'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs'], 'target': 'PsumRegFile', 'type': 'datatype'}
        ])
        
        # 层2: WeightRegFile temporal - 分配K的一部分因子
        k_factor_1 = min(12, K)  # 限制在容量范围内
        mapping.extend([
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_factor_1} C=1', 'permutation': 'RSPQNKC', 'target': 'WeightRegFile', 'type': 'temporal'},
            {'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights'], 'target': 'WeightRegFile', 'type': 'datatype'}
        ])
        
        # 层3: InputRegFile temporal - 保持最小
        mapping.extend([
            {'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'InputRegFile', 'type': 'temporal'},
            {'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs'], 'target': 'InputRegFile', 'type': 'datatype'}
        ])
        
        # 层4: DummyBuffer - 关键层，控制MAC实例数
        # 对于质数维度，优先分配在temporal
        q_temporal = Q if Q <= 16 else 1  # 如果Q太大，留给DRAM
        r_temporal = R
        s_temporal = S
        
        # spatial因子要控制MAC实例数不超过256
        k_spatial = min(2, K // k_factor_1) if K > k_factor_1 else 1
        c_spatial = min(4, C) if C > 1 else 1
        
        # 确保spatial因子乘积不超过MAC限制
        total_spatial = k_spatial * c_spatial
        if total_spatial > 16:  # 保守限制
            k_spatial = 2
            c_spatial = 2
        
        mapping.extend([
            {'factors': f'R={r_temporal} S={s_temporal} P=1 Q={q_temporal} N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'DummyBuffer', 'type': 'temporal'},
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}', 'permutation': 'RSPQNKC', 'target': 'DummyBuffer', 'type': 'spatial'},
            {'bypass': ['Inputs', 'Weights', 'Outputs'], 'target': 'DummyBuffer', 'type': 'datatype'}
        ])
        
        # 层5: GlobalBuffer - 进一步分配
        p_global = min(P, 4) if P > 1 else 1
        q_remaining_global = Q // q_temporal if Q > q_temporal else 1
        q_global = min(q_remaining_global, 4) if q_remaining_global > 1 else 1
        
        k_global_spatial = min(2, K // (k_factor_1 * k_spatial)) if K > (k_factor_1 * k_spatial) else 1
        c_global_spatial = min(4, C // c_spatial) if C > c_spatial else 1
        
        mapping.extend([
            {'factors': f'R=1 S=1 P={p_global} Q={q_global} N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'GlobalBuffer', 'type': 'temporal'},
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_global_spatial} C={c_global_spatial}', 'permutation': 'RSPQNKC', 'target': 'GlobalBuffer', 'type': 'spatial'},
            {'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs'], 'target': 'GlobalBuffer', 'type': 'datatype'}
        ])
        
        # 层6: DRAM temporal - 分配所有剩余因子，确保精确匹配
        # 计算已分配的因子
        allocated_p = p_global
        allocated_q = q_temporal * q_global
        allocated_k = k_factor_1 * k_spatial * k_global_spatial
        allocated_c = c_spatial * c_global_spatial
        
        # 计算剩余因子，确保乘积精确等于原始维度
        p_remaining = P // allocated_p if P % allocated_p == 0 else P
        q_remaining = Q // allocated_q if Q % allocated_q == 0 else Q
        k_remaining = K // allocated_k if K % allocated_k == 0 else K
        c_remaining = C // allocated_c if C % allocated_c == 0 else C
        
        # 如果除不尽，调整分配策略
        if P % allocated_p != 0:
            p_global = 1
            p_remaining = P
        if Q % allocated_q != 0:
            q_temporal = 1
            q_global = 1
            q_remaining = Q
        if K % allocated_k != 0:
            k_factor_1 = 1
            k_spatial = 1
            k_global_spatial = 1
            k_remaining = K
        if C % allocated_c != 0:
            c_spatial = 1
            c_global_spatial = 1
            c_remaining = C
        
        # 重新构建mapping，使用调整后的因子
        mapping = []
        
        # 重新添加所有层，使用最终确定的因子
        mapping.extend([
            {'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'PsumRegFile', 'type': 'temporal'},
            {'bypass': ['Weights', 'Inputs'], 'keep': ['Outputs'], 'target': 'PsumRegFile', 'type': 'datatype'}
        ])
        
        mapping.extend([
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_factor_1} C=1', 'permutation': 'RSPQNKC', 'target': 'WeightRegFile', 'type': 'temporal'},
            {'bypass': ['Inputs', 'Outputs'], 'keep': ['Weights'], 'target': 'WeightRegFile', 'type': 'datatype'}
        ])
        
        mapping.extend([
            {'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'InputRegFile', 'type': 'temporal'},
            {'bypass': ['Weights', 'Outputs'], 'keep': ['Inputs'], 'target': 'InputRegFile', 'type': 'datatype'}
        ])
        
        mapping.extend([
            {'factors': f'R={r_temporal} S={s_temporal} P=1 Q={q_temporal} N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'DummyBuffer', 'type': 'temporal'},
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_spatial} C={c_spatial}', 'permutation': 'RSPQNKC', 'target': 'DummyBuffer', 'type': 'spatial'},
            {'bypass': ['Inputs', 'Weights', 'Outputs'], 'target': 'DummyBuffer', 'type': 'datatype'}
        ])
        
        mapping.extend([
            {'factors': f'R=1 S=1 P={p_global} Q={q_global} N=1 K=1 C=1', 'permutation': 'RSPQNKC', 'target': 'GlobalBuffer', 'type': 'temporal'},
            {'factors': f'R=1 S=1 P=1 Q=1 N=1 K={k_global_spatial} C={c_global_spatial}', 'permutation': 'RSPQNKC', 'target': 'GlobalBuffer', 'type': 'spatial'},
            {'bypass': ['Weights'], 'keep': ['Inputs', 'Outputs'], 'target': 'GlobalBuffer', 'type': 'datatype'}
        ])
        
        mapping.extend([
            {'factors': f'R=1 S=1 P={p_remaining} Q={q_remaining} N={N} K={k_remaining} C={c_remaining}', 'permutation': 'RSPQNKC', 'target': 'DRAM', 'type': 'temporal'},
            {'keep': ['Inputs', 'Outputs', 'Weights'], 'target': 'DRAM', 'type': 'datatype'}
        ])
        
        # 验证因子乘积
        total_p = p_global * p_remaining
        total_q = q_temporal * q_global * q_remaining
        total_k = k_factor_1 * k_spatial * k_global_spatial * k_remaining
        total_c = c_spatial * c_global_spatial * c_remaining
        
        print(f"[DEBUG] 因子验证: P={total_p}(期望{P}), Q={total_q}(期望{Q}), K={total_k}(期望{K}), C={total_c}(期望{C})")
        
        return {'mapping': mapping}
    
    def _generate_action_influenced_mapping(
        self, 
        dimension_use: list, 
        order_action: np.ndarray,
        parallel_action: np.ndarray, 
        tile_action: np.ndarray,
        sp_tile_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        🔥 核心重构：纯数学的动作→mapping映射，无人工偏好
        让RL策略网络自己学习最优的tiling策略
        """
        N, K, C, P, Q, R, S = dimension_use
        print(f"[PURE_MAPPING] 纯数学动作映射: 维度{dimension_use}")
        print(f"[PURE_MAPPING] 动作片段: order={order_action[:3]}, tile={tile_action[:3]}")
        
        # 🔥 关键：使用Soter启发的智能映射器，问题规模自适应
        soter_mapper = get_soter_inspired_mapper()
        
        # 重新组合完整动作向量
        full_action = np.concatenate([order_action, parallel_action, tile_action, sp_tile_action])
        
        # Soter启发映射：动作 → mapping
        mapping_config = soter_mapper.action_to_mapping(
            full_action, dimension_use, order_action
        )
        
        return mapping_config
    
    def convert_phase2_action_to_mapping(
        self,
        index: int,
        delta: float,
        base_mapping_path: str,
        output_dir: str
    ) -> str:
        """
        阶段2：根据index+delta生成增量式mapping配置
        
        Args:
            index: 要修改的维度索引 (0-335)
            delta: 修改的增量值
            base_mapping_path: 基础mapping配置文件路径
            output_dir: 输出目录
            
        Returns:
            生成的mapping.yaml文件路径
        """
        # 加载基础mapping配置
        with open(base_mapping_path, 'r') as f:
            base_config = yaml.safe_load(f)
        
        # 根据index确定要修改的维度类型和位置
        dim_type, local_idx = self._index_to_dim_location(index)
        
        # 应用增量修改
        modified_config = self._apply_delta_to_config(
            base_config, dim_type, local_idx, delta
        )
        
        # 保存修改后的mapping文件
        os.makedirs(output_dir, exist_ok=True)
        mapping_path = os.path.join(output_dir, "mapping_modified.yaml")
        
        with open(mapping_path, 'w') as f:
            yaml.dump(modified_config, f, default_flow_style=False)
        
        return mapping_path
    
    def _index_to_dim_location(self, index: int) -> Tuple[str, int]:
        """
        将全局索引转换为维度类型和局部索引
        """
        dims = self.mapping_dims
        
        if index < dims['order']:
            return 'order', index
        elif index < dims['order'] + dims['parallel']:
            return 'parallel', index - dims['order']
        elif index < dims['order'] + dims['parallel'] + dims['tile']:
            return 'tile', index - dims['order'] - dims['parallel']
        else:
            return 'sp_tile', index - dims['order'] - dims['parallel'] - dims['tile']
    
    def _create_mapping_config(
        self,
        order_action: np.ndarray,
        parallel_action: np.ndarray, 
        tile_action: np.ndarray,
        sp_tile_action: np.ndarray,
        arch_path: str,
        problem_path: str
    ) -> Dict[str, Any]:
        """
        使用已知可工作的mapping模板，基于动作进行修改
        """
        # 🔥 完全移除模板依赖：直接使用纯数学映射器
        # 让diffusion policy通过state→action学习适应所有问题规模
        
        # 读取当前问题维度
        with open(problem_path, 'r') as f:
            current_problem = yaml.safe_load(f)
        current_dims = current_problem['problem']['instance']
        
        print(f"[UNIFIED] 使用统一纯数学映射器，问题规模感知")
        dimension_use = [current_dims.get('N', 1), current_dims.get('K', 1), current_dims.get('C', 1),
                       current_dims.get('P', 1), current_dims.get('Q', 1), current_dims.get('R', 1), current_dims.get('S', 1)]
        return self._generate_action_influenced_mapping(dimension_use, order_action, parallel_action, tile_action, sp_tile_action)
    
    def _modify_base_mapping_with_actions(
        self,
        base_config: Dict[str, Any],
        order_action: np.ndarray,
        parallel_action: np.ndarray,
        tile_action: np.ndarray, 
        sp_tile_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        基于动作全面修改mapping配置：order + parallel + tile factors + spatial factors
        """
        import copy
        modified_config = copy.deepcopy(base_config)
        
        if 'mapping' not in modified_config:
            return modified_config
        
        # 获取problem维度约束
        problem_constraints = self._get_problem_constraints()
        
        # 重构映射项：按层级顺序修改
        temporal_idx = 0
        spatial_idx = 0
        
        for item in modified_config['mapping']:
            target = item.get('target', '')
            mapping_type = item.get('type', '')
            
            # 1. 修改 permutation (基于 order_action)
            if 'permutation' in item and temporal_idx < len(order_action):
                item['permutation'] = self._modify_permutation_with_action(
                    item['permutation'], 
                    order_action[temporal_idx:temporal_idx+7]
                )
                temporal_idx += 7
            
            # 2. 修改 temporal factors (基于 tile_action) 
            if mapping_type == 'temporal' and 'factors' in item:
                if temporal_idx <= len(tile_action):
                    item['factors'] = self._modify_factors_with_constraints(
                        item['factors'],
                        tile_action[temporal_idx:temporal_idx+7],
                        problem_constraints
                    )
                    temporal_idx += 7
            
            # 3. 修改 spatial factors (基于 sp_tile_action)
            elif mapping_type == 'spatial' and 'factors' in item:
                if spatial_idx < len(sp_tile_action):
                    item['factors'] = self._modify_factors_with_constraints(
                        item['factors'],
                        sp_tile_action[spatial_idx:spatial_idx+7], 
                        problem_constraints
                    )
                    spatial_idx += 7
            
            # 4. 修改 parallel 配置 (基于 parallel_action)
            # 这个需要更复杂的逻辑，先保持简单处理
            
        return modified_config
    
    def _get_problem_constraints(self) -> Dict[str, int]:
        """
        获取problem的维度约束
        """
        # 从当前problem文件中读取维度约束
        if hasattr(self, '_current_problem_path') and os.path.exists(self._current_problem_path):
            try:
                with open(self._current_problem_path, 'r') as f:
                    problem_config = yaml.safe_load(f)
                
                if 'problem' in problem_config and 'instance' in problem_config['problem']:
                    return problem_config['problem']['instance']
            except:
                pass
        
        # 默认约束（layer-1的实际值）
        return {
            'R': 3, 'S': 3, 'P': 240, 'Q': 24, 
            'N': 1, 'K': 32, 'C': 16
        }
    
    def _modify_factors_with_constraints(
        self, 
        factors_str: str, 
        action_slice: np.ndarray,
        constraints: Dict[str, int]
    ) -> str:
        """
        基于动作修改factors，使用prime_registry确保约束满足
        """
        # 解析原始factors
        factors_dict = {}
        for factor_pair in factors_str.split():
            if '=' in factor_pair:
                dim, val = factor_pair.split('=')
                factors_dict[dim] = int(val)
        
        if len(factors_dict) == 0 or len(action_slice) == 0:
            return factors_str
        
        # 使用 prime_registry 进行智能因子分解与修复
        dim_names = list(factors_dict.keys())
        
        for i, dim in enumerate(dim_names):
            if i < len(action_slice) and dim in constraints:
                constraint_val = constraints[dim]
                
                # 使用 prime_registry 的 clip_and_repair 功能
                # 将单个动作值扩展为7维prime槽位
                action_for_dim = np.zeros(7)
                if i < len(action_slice):
                    # 将动作值映射到不同素因子槽位
                    action_for_dim[0] = action_slice[i]  # 主要动作
                    if i + 1 < len(action_slice):
                        action_for_dim[1] = action_slice[i + 1] * 0.5  # 次要动作
                
                # 使用 prime_registry 修复为合法因子
                repaired_slots = self.prime_registry.clip_and_repair_factors(
                    action_for_dim, constraint_val, max_slots=7
                )
                
                # 计算新的factor值
                new_factor = 1
                for slot_idx, count in enumerate(repaired_slots):
                    if slot_idx < len(self.prime_factors) and count > 0:
                        prime = self.prime_factors[slot_idx]
                        new_factor *= (prime ** count)
                
                # 确保不超过约束
                factors_dict[dim] = min(new_factor, constraint_val)
        
        # 重新构造factors字符串
        return ' '.join([f'{dim}={factors_dict[dim]}' for dim in dim_names])
    
    def _modify_permutation_with_action(self, permutation_str: str, action_slice: np.ndarray) -> str:
        """
        基于动作修改permutation顺序，保持factors约束满足
        """
        if len(action_slice) == 0:
            return permutation_str
        
        # 将permutation字符串转换为字符列表
        dims = list(permutation_str)
        
        if len(dims) == 0:
            return permutation_str
        
        # 基于动作权重重新排列维度顺序
        action_weights = action_slice[:len(dims)]
        
        # 根据动作值排序维度
        sorted_indices = np.argsort(-np.abs(action_weights))  # 降序排列
        
        # 重新排列permutation
        new_permutation = ''.join([dims[i] for i in sorted_indices])
        
        return new_permutation
    
    def _modify_factors_string(self, factors_str: str, action_slice: np.ndarray) -> str:
        """
        基于动作智能修改factors，保持乘积约束
        """
        # 解析原始factors
        factors_dict = {}
        for factor_pair in factors_str.split():
            if '=' in factor_pair:
                dim, val = factor_pair.split('=')
                factors_dict[dim] = int(val)
        
        if len(factors_dict) == 0 or len(action_slice) == 0:
            return factors_str
        
        # 🔥 关键修复：基于动作智能重分配factors
        dim_names = list(factors_dict.keys())
        original_factors = list(factors_dict.values())
        
        # 计算总乘积（必须保持不变以满足约束）
        total_product = 1
        for val in original_factors:
            total_product *= val
        
        if total_product <= 1:
            return factors_str  # 如果乘积为1，不修改
        
        # 基于动作重新分配factors，但保持总乘积不变
        action_weights = np.abs(action_slice[:len(dim_names)])
        if action_weights.sum() == 0:
            action_weights = np.ones_like(action_weights)
        
        # 归一化权重
        action_weights = action_weights / action_weights.sum()
        
        # 重新分配factors（保持乘积约束）
        new_factors = []
        remaining_product = total_product
        
        for i, weight in enumerate(action_weights[:-1]):  # 除了最后一个
            # 根据权重分配factor，但限制在合理范围内
            if remaining_product > 1:
                # 计算建议的factor值
                suggested_factor = max(1, int(weight * total_product * len(dim_names)))
                
                # 找到remaining_product的因子中最接近suggested_factor的
                best_factor = 1
                for factor in range(1, min(suggested_factor + 3, remaining_product + 1)):
                    if remaining_product % factor == 0:
                        best_factor = factor
                
                new_factors.append(best_factor)
                remaining_product //= best_factor
            else:
                new_factors.append(1)
        
        # 最后一个dimension获得剩余的乘积
        new_factors.append(remaining_product)
        
        # 更新factors_dict
        for i, dim in enumerate(dim_names):
            if i < len(new_factors):
                factors_dict[dim] = new_factors[i]
        
        # 重新构造factors字符串
        return ' '.join([f'{dim}={factors_dict[dim]}' for dim in dim_names])
    
    def _action_to_factors(self, action: np.ndarray) -> Dict[str, int]:
        """
        将动作转换为因子配置
        """
        factors = {}
        max_len = min(len(action), len(self.prime_factors))
        for i in range(max_len):
            prime = self.prime_factors[i]
            # 将连续动作转换为离散因子
            factor_val = max(1, int(np.exp(action[i]) + 0.5))
            factors[f'P{prime}'] = factor_val
        
        return factors
    
    def _action_to_permutation(self, action: np.ndarray) -> List[str]:
        """
        将动作转换为排列配置
        """
        # 简化版本：根据动作值排序生成排列
        max_len = min(len(action), len(self.prime_factors))
        if max_len == 0:
            return []
        
        dim_names = [f'P{p}' for p in self.prime_factors[:max_len]]
        sorted_indices = np.argsort(action[:max_len])
        return [dim_names[i] for i in sorted_indices]
    
    def _apply_delta_to_config(
        self,
        config: Dict[str, Any],
        dim_type: str,
        local_idx: int, 
        delta: float
    ) -> Dict[str, Any]:
        """
        对配置应用增量修改 - Phase2的核心实现
        
        Args:
            config: 基础mapping配置
            dim_type: 维度类型 (order, parallel, tile, sp_tile)
            local_idx: 在该类型中的局部索引
            delta: 增量值
        """
        import copy
        modified_config = copy.deepcopy(config)
        
        if 'mapping' not in modified_config or abs(delta) < 1e-6:
            return modified_config
        
        # 获取problem约束
        problem_constraints = self._get_problem_constraints()
        
        # 根据 dim_type 确定要修改的目标
        if dim_type == 'order':
            # 修改permutation：在指定位置交换相邻维度
            self._apply_delta_to_permutation(modified_config, local_idx, delta)
        
        elif dim_type in ['tile', 'sp_tile']:
            # 修改factors：在指定位置应用增量
            mapping_type = 'temporal' if dim_type == 'tile' else 'spatial'
            self._apply_delta_to_factors(
                modified_config, mapping_type, local_idx, delta, problem_constraints
            )
        
        elif dim_type == 'parallel':
            # 修改并行配置：暂时简单处理
            self._apply_delta_to_parallel(modified_config, local_idx, delta)
        
        return modified_config
    
    def _apply_delta_to_permutation(self, config: Dict[str, Any], local_idx: int, delta: float):
        """对permutation应用增量修改"""
        for item in config.get('mapping', []):
            if 'permutation' in item:
                perm_str = item['permutation']
                perm_list = list(perm_str)
                
                # 基于delta决定交换方向
                if len(perm_list) > 1:
                    swap_idx = local_idx % (len(perm_list) - 1)
                    
                    if delta > 0:
                        # 正delta：向右交换
                        next_idx = (swap_idx + 1) % len(perm_list)
                        perm_list[swap_idx], perm_list[next_idx] = perm_list[next_idx], perm_list[swap_idx]
                    elif delta < 0:
                        # 负delta：向左交换
                        prev_idx = (swap_idx - 1) % len(perm_list)
                        perm_list[swap_idx], perm_list[prev_idx] = perm_list[prev_idx], perm_list[swap_idx]
                    
                    item['permutation'] = ''.join(perm_list)
                break  # 只修改第一个找到的permutation
    
    def _apply_delta_to_factors(self, config: Dict[str, Any], mapping_type: str, 
                               local_idx: int, delta: float, constraints: Dict[str, int]):
        """对factors应用增量修改"""
        target_count = 0
        
        for item in config.get('mapping', []):
            if item.get('type') == mapping_type and 'factors' in item:
                if target_count == local_idx // 7:  # 确定目标映射项
                    factors_str = item['factors']
                    
                    # 解析factors
                    factors_dict = {}
                    for factor_pair in factors_str.split():
                        if '=' in factor_pair:
                            dim, val = factor_pair.split('=')
                            factors_dict[dim] = int(val)
                    
                    # 应用delta到指定维度
                    dim_names = list(factors_dict.keys())
                    if dim_names:
                        target_dim_idx = (local_idx % 7) % len(dim_names)
                        target_dim = dim_names[target_dim_idx]
                        
                        if target_dim in constraints:
                            constraint_val = constraints[target_dim]
                            old_val = factors_dict[target_dim]
                            
                            # 计算新值（clip到约束范围）
                            if delta > 0:
                                # 正增量：寻找下一个合法因子
                                new_val = old_val
                                for candidate in range(old_val + 1, constraint_val + 1):
                                    if constraint_val % candidate == 0:
                                        new_val = candidate
                                        break
                            else:
                                # 负增量：寻找前一个合法因子
                                new_val = old_val
                                for candidate in range(old_val - 1, 0, -1):
                                    if constraint_val % candidate == 0:
                                        new_val = candidate
                                        break
                            
                            factors_dict[target_dim] = new_val
                            
                            # 重构factors字符串
                            item['factors'] = ' '.join([f'{dim}={factors_dict[dim]}' for dim in dim_names])
                    
                    break
                
                target_count += 1
    
    def _apply_delta_to_parallel(self, config: Dict[str, Any], local_idx: int, delta: float):
        """对parallel配置应用增量修改（简化实现）"""
        # 暂时简单处理：不修改parallel配置
        # 实际实现需要更复杂的并行层级理解
        pass


class SolutionBEnvironment:
    """
    方案B的环境包装器，支持阶段切换的Timeloop仿真
    """
    
    def __init__(self, 
                 policy: SolutionBPolicy,
                 adapter: SolutionBTimeloopAdapter,
                 timeloop_config_dir: str = "/tmp/timeloop_configs"):
        self.policy = policy
        self.adapter = adapter
        self.config_dir = timeloop_config_dir
        self.current_phase = 1
        self.base_mapping_path = None
        
    def reset(self, arch_path: str, problem_path: str) -> torch.Tensor:
        """
        重置环境，返回初始状态
        """
        self.arch_path = arch_path
        self.problem_path = problem_path
        self.current_phase = 1
        self.base_mapping_path = None
        
        # 保存路径到adapter中供timeloop仿真使用
        self.adapter._current_arch_path = arch_path
        self.adapter._current_problem_path = problem_path
        
        # 从problem和arch文件中提取状态特征
        state = self._extract_state_features(arch_path, problem_path)
        return state
    
    def step(self, state: torch.Tensor, external_output: Dict = None) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        """
        执行一步动作
        
        Returns:
            next_state, reward, done, info
        """
        with torch.no_grad():
            # 根据当前阶段获取动作
            if self.current_phase == 1:
                # 🔥 关键修复：优先使用外部动作，避免二次采样覆盖
                if external_output is not None:
                    print(f"[DEBUG] 使用外部动作，避免环境二次采样")
                    output = external_output
                    action = output['action'].squeeze(0) if output['action'].dim() > 1 else output['action']
                else:
                    # 阶段1：全维度动作（fallback）
                    print(f"[DEBUG] 环境内部采样（fallback模式）")
                    output = self.policy(state.unsqueeze(0), phase=1, training=False)
                    action = output['action'].squeeze(0)  # (336,)
                
                # 转换为mapping配置
                mapping_path = self.adapter.convert_phase1_action_to_mapping(
                    action, self.arch_path, self.problem_path, 
                    os.path.join(self.config_dir, f"phase1")
                )
                
                self.base_mapping_path = mapping_path
                
                # 运行timeloop仿真
                reward, is_valid_phase1, metrics = self._run_timeloop_simulation(mapping_path)
                
                # 转换到阶段2
                self.current_phase = 2
                done = False
                
            else:
                # 🔥 关键修复：阶段2也优先使用外部动作
                if external_output is not None:
                    print(f"[DEBUG] 阶段2使用外部动作")
                    output = external_output
                    index_logits = output['index_logits'].squeeze(0) if output['index_logits'].dim() > 1 else output['index_logits']
                    delta = output['delta'].squeeze(0).item() if output['delta'].dim() > 0 else output['delta'].item()
                else:
                    # 阶段2：index + delta动作（fallback）
                    print(f"[DEBUG] 阶段2环境内部采样（fallback模式）")
                    output = self.policy(state.unsqueeze(0), phase=2, training=False)
                    index_logits = output['index_logits'].squeeze(0)  # (336,)
                    delta = output['delta'].squeeze(0).item()  # scalar
                
                # 选择最优索引
                selected_index = torch.argmax(index_logits).item()
                
                # 生成增量mapping配置
                mapping_path = self.adapter.convert_phase2_action_to_mapping(
                    selected_index, delta, self.base_mapping_path,
                    os.path.join(self.config_dir, f"phase2")
                )
                
                # 运行timeloop仿真
                reward, is_valid_phase2, metrics = self._run_timeloop_simulation(mapping_path)
                done = True
        
        # 🔥 关键修复：基于Timeloop执行成功判断有效性，而非reward阈值
        final_is_valid = locals().get('is_valid_phase1', locals().get('is_valid_phase2', False))
        
        info = {
            'phase': self.current_phase,
            'mapping_path': mapping_path,
            'k': output.get('k', 1),
            'is_valid': final_is_valid,  # 基于Timeloop成功判断mapping有效性
            'metrics': locals().get('metrics', {})  # P0修复：传递metrics用于对比评估
        }
        
        if self.current_phase == 2:
            info.update({
                'selected_index': locals().get('selected_index', -1),
                'delta': locals().get('delta', 0.0)
            })
        
        return state, reward, done, info
    
    def _extract_state_features(self, arch_path: str, problem_path: str) -> torch.Tensor:
        """
        从arch和problem文件中提取真实的252维状态特征
        """
        try:
            state_features = []
            
            # 1. 解析problem维度 (7维: R,S,P,Q,N,K,C)
            problem_dims = self._parse_problem_dimensions(problem_path)
            state_features.extend([
                np.log10(max(problem_dims.get('R', 1), 1)),
                np.log10(max(problem_dims.get('S', 1), 1)),
                np.log10(max(problem_dims.get('P', 1), 1)),
                np.log10(max(problem_dims.get('Q', 1), 1)),
                np.log10(max(problem_dims.get('N', 1), 1)),
                np.log10(max(problem_dims.get('K', 1), 1)),
                np.log10(max(problem_dims.get('C', 1), 1))
            ])
            
            # 2. 解析arch特征 (约30维: 缓存大小、带宽、PE数组等)
            arch_features = self._parse_arch_features(arch_path)
            state_features.extend(arch_features)
            
            # 3. 计算衍生特征 (约20维: MACs、memory ratio等)
            derived_features = self._compute_derived_features(problem_dims, arch_features)
            state_features.extend(derived_features)
            
            # 4. 补齐到252维（用零填充或重复最后几个特征）
            while len(state_features) < 252:
                if len(state_features) >= 57:  # 7+30+20
                    # 重复最后几个特征
                    state_features.append(state_features[-1])
                else:
                    state_features.append(0.0)
            
            # 截断到252维
            state_features = state_features[:252]
            
            # 转换为tensor
            state = torch.tensor(state_features, dtype=torch.float32, device=self.policy.device)
            
        except Exception as e:
            print(f"[WARNING] 状态特征提取失败，使用零向量: {e}")
            # 出错时使用零向量，但维度正确
            state = torch.zeros(252, dtype=torch.float32, device=self.policy.device)
        
        return state
    
    def _parse_problem_dimensions(self, problem_path: str) -> Dict[str, int]:
        """解析problem.yaml中的维度"""
        try:
            with open(problem_path, 'r') as f:
                problem_config = yaml.safe_load(f)
            
            if 'problem' in problem_config and 'instance' in problem_config['problem']:
                instance = problem_config['problem']['instance']
                return {
                    'R': instance.get('R', 1),
                    'S': instance.get('S', 1), 
                    'P': instance.get('P', 1),
                    'Q': instance.get('Q', 1),
                    'N': instance.get('N', 1),
                    'K': instance.get('K', 1),
                    'C': instance.get('C', 1)
                }
        except Exception:
            pass
        
        # 默认值
        return {'R': 1, 'S': 1, 'P': 1, 'Q': 1, 'N': 1, 'K': 1, 'C': 1}
    
    def _parse_arch_features(self, arch_path: str) -> List[float]:
        """解析arch.yaml中的硬件特征 (~30维)"""
        try:
            with open(arch_path, 'r') as f:
                arch_config = yaml.safe_load(f)
            
            features = []
            
            # PE阵列配置
            pe_config = arch_config.get('architecture', {}).get('subtree', [])
            for item in pe_config:
                if 'name' in item:
                    if 'PE' in item['name'] or 'MACC' in item['name']:
                        # PE相关属性
                        attrs = item.get('attributes', {})
                        features.extend([
                            np.log10(max(attrs.get('meshX', 1), 1)),
                            np.log10(max(attrs.get('meshY', 1), 1)),
                            np.log10(max(attrs.get('instances', 1), 1))
                        ])
                    elif 'Buffer' in item['name'] or 'SRAM' in item['name']:
                        # 缓存相关属性
                        attrs = item.get('attributes', {})
                        features.extend([
                            np.log10(max(attrs.get('entries', 1), 1)),
                            np.log10(max(attrs.get('width', 1), 1)),
                            np.log10(max(attrs.get('block-size', 1), 1))
                        ])
            
            # 补齐到约30维
            while len(features) < 30:
                features.append(0.0)
            
            return features[:30]
            
        except Exception:
            # 默认零特征
            return [0.0] * 30
    
    def _compute_derived_features(self, problem_dims: Dict[str, int], 
                                 arch_features: List[float]) -> List[float]:
        """计算衍生特征 (~20维)"""
        try:
            # 计算总MACs
            total_macs = 1
            for dim_val in problem_dims.values():
                total_macs *= dim_val
            
            # 计算各种比率和复杂度指标
            features = [
                np.log10(max(total_macs, 1)),  # 总计算量
                np.log10(max(problem_dims['P'] * problem_dims['Q'], 1)),  # 输出大小
                np.log10(max(problem_dims['R'] * problem_dims['S'], 1)),  # 卷积核大小
                np.log10(max(problem_dims['K'] * problem_dims['C'], 1)),  # 通道复杂度
                problem_dims['R'] / max(problem_dims['S'], 1),  # 核形状比
                problem_dims['P'] / max(problem_dims['Q'], 1),  # 输出形状比
                problem_dims['K'] / max(problem_dims['C'], 1),  # 通道比
            ]
            
            # 补齐到20维
            while len(features) < 20:
                features.append(0.0)
            
            return features[:20]
            
        except Exception:
            return [0.0] * 20
    
    def _run_timeloop_simulation(self, mapping_path: str) -> Tuple[float, bool]:
        """
        运行Timeloop仿真并返回奖励 - 使用统一的TimeloopRunner
        """
        import tempfile
        import shutil
        
        try:
            # 创建临时工作目录
            with tempfile.TemporaryDirectory() as temp_dir:
                # 复制必要的配置文件到临时目录
                shutil.copy(mapping_path, os.path.join(temp_dir, "map.yaml"))  # 注意文件名统一
                
                # 复制arch和problem文件（使用Environment的路径属性）
                if not hasattr(self, 'arch_path') or not os.path.exists(self.arch_path):
                    raise FileNotFoundError(f"Environment未设置arch_path或文件不存在: {getattr(self, 'arch_path', 'None')}")
                if not hasattr(self, 'problem_path') or not os.path.exists(self.problem_path):
                    raise FileNotFoundError(f"Environment未设置problem_path或文件不存在: {getattr(self, 'problem_path', 'None')}")
                
                shutil.copy(self.arch_path, os.path.join(temp_dir, "arch.yaml"))
                shutil.copy(self.problem_path, os.path.join(temp_dir, "problem.yaml"))
                
                # 检查是否有sparse配置（如果mapping目录中存在）
                mapping_dir = os.path.dirname(mapping_path)
                sparse_src = os.path.join(mapping_dir, "sparse.yaml")
                if os.path.exists(sparse_src):
                    shutil.copy(sparse_src, os.path.join(temp_dir, "sparse.yaml"))
                
                # 使用带缓存的TimeloopRunner
                runner = CachedTimeloopRunner(
                    workdir=temp_dir,
                    timeout_seconds=30,
                    max_retries=1,
                    force_conda_env=None,  # 放宽环境检查
                    cache_file="/tmp/solution_b_timeloop_cache.json"
                )
                
                # 运行仿真并获取指标
                metrics = runner.run()
                
                # 🔥 关键修复：基于Timeloop成功与否判断有效性
                is_valid = (
                    metrics is not None and 
                    metrics.get('cycles', 0) > 0 and 
                    metrics.get('energy', 0) > 0 and
                    metrics.get('utilization', 0) > 0
                )
                
                # P1增强：使用moving_baseline归一化，提高信号敏感度
                reward_fn = get_reward_function(mode="multi_objective", normalization="moving_baseline")
                reward_result = reward_fn.compute_reward(metrics, is_valid=is_valid)
                reward = reward_result["reward"]
                
                # P1增强：详细的奖励信号质量日志
                print(f"[INFO] Timeloop指标: Util={metrics['utilization']:.3f}, "
                      f"Energy={metrics['energy']:.0f}, EDP={metrics.get('edp', 0):.1f}, Reward={reward:.3f}")
                print(f"      奖励分解: Util_reward={reward_result['util_component']:.3f}, "
                      f"Energy_reward={reward_result['energy_component']:.3f}, "
                      f"Util_penalty={reward_result.get('util_penalty', 0):.3f}, Valid={is_valid}")
                print(f"      原始指标: Util_raw={metrics['utilization']:.3f}, "
                      f"Energy_raw={metrics['energy']:.1f}, "
                      f"Cycles_raw={metrics.get('cycles', 0):.0f}")
                print(f"      归一化后: norm_util={reward_result.get('norm_util', 0):.3f}, "
                      f"norm_energy={reward_result.get('norm_energy', 0):.3f}")
                
                return reward, is_valid, metrics
                
        except Exception as e:
            print(f"[ERROR] Timeloop仿真失败: {e}")
            return -1000.0, False, {}  # 严格惩罚，标记为无效


def create_solution_b_environment(
    policy_checkpoint: str,
    device: str = "cuda:0"
) -> SolutionBEnvironment:
    """
    创建方案B环境
    """
    # 加载训练好的策略
    checkpoint = torch.load(policy_checkpoint, map_location=device)
    
    policy = SolutionBPolicy(
        state_dim=checkpoint['config']['state_dim'],
        action_dim=checkpoint['config']['action_dim'],
        hidden_dim=checkpoint['config']['hidden_dim'],
        device=device
    )
    policy.load_state_dict(checkpoint['policy_state_dict'])
    policy.eval()
    
    # 创建适配器
    adapter = SolutionBTimeloopAdapter(device=device)
    
    # 创建环境
    env = SolutionBEnvironment(policy, adapter)
    
    return env


if __name__ == "__main__":
    print("测试方案B到Timeloop的适配器...")
    
    # 创建测试策略
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    policy = SolutionBPolicy(device=device)
    adapter = SolutionBTimeloopAdapter(device=device)
    
    print("测试阶段1动作转换...")
    test_action = torch.randn(336, device=device)
    
    try:
        mapping_path = adapter.convert_phase1_action_to_mapping(
            test_action,
            arch_path="/root/GRL-tensortuing/experiment930/test_arch.yaml",
            problem_path="/root/GRL-tensortuing/experiment930/test_problem.yaml", 
            output_dir="/root/GRL-tensortuing/experiment930/test_output"
        )
        print(f"✅ 阶段1转换成功: {mapping_path}")
    except Exception as e:
        print(f"❌ 阶段1转换失败: {e}")
    
    print("测试阶段2动作转换...")
    try:
        # 创建一个虚拟的基础mapping文件
        base_config = {'mapping': [{'target': 'test', 'factors': {'P2': 2, 'P3': 3}}]}
        base_path = "/root/GRL-tensortuing/experiment930/base_mapping.yaml"
        with open(base_path, 'w') as f:
            yaml.dump(base_config, f)
        
        modified_path = adapter.convert_phase2_action_to_mapping(
            index=42, delta=0.1, base_mapping_path=base_path,
            output_dir="/root/GRL-tensortuing/experiment930/test_output"
        )
        print(f"✅ 阶段2转换成功: {modified_path}")
    except Exception as e:
        print(f"❌ 阶段2转换失败: {e}")
    
    print("测试完整环境...")
    try:
        env = SolutionBEnvironment(policy, adapter)
        state = env.reset("/root/GRL-tensortuing/experiment930/test_arch.yaml", "/root/GRL-tensortuing/experiment930/test_problem.yaml")
        
        # 阶段1
        next_state, reward1, done1, info1 = env.step(state)
        print(f"✅ 阶段1仿真: reward={reward1:.3f}, phase={info1['phase']}, k={info1['k']}")
        
        # 阶段2
        next_state, reward2, done2, info2 = env.step(state)
        print(f"✅ 阶段2仿真: reward={reward2:.3f}, phase={info2['phase']}, index={info2.get('selected_index')}, delta={info2.get('delta', 0):.3f}")
        
    except Exception as e:
        print(f"❌ 环境测试失败: {e}")
    
    print("✅ 方案B适配器测试完成！")
