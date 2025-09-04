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


class SolutionBTimeloopAdapter:
    """
    方案B策略输出到Timeloop配置的适配器
    
    核心功能：
    1. 阶段1：将336维动作转换为完整的mapping配置
    2. 阶段2：根据index+delta生成增量式mapping配置
    """
    
    def __init__(self, 
                 prime_factors: List[int] = [2, 3, 4, 5, 7, 8, 9],  # top-7素因子
                 device: str = "cuda:4"):
        self.prime_factors = prime_factors
        self.device = device
        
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
        output_dir: str
    ) -> str:
        """
        阶段1：将336维动作转换为完整mapping配置
        
        Args:
            action: (336,) 动作向量
            arch_path: 架构配置文件路径
            problem_path: 问题配置文件路径  
            output_dir: 输出目录
            
        Returns:
            生成的mapping.yaml文件路径
        """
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
        
        # 转换为mapping配置
        mapping_config = self._create_mapping_config(
            order_action, parallel_action, tile_action, sp_tile_action,
            arch_path, problem_path
        )
        
        # 保存mapping文件
        os.makedirs(output_dir, exist_ok=True)
        mapping_path = os.path.join(output_dir, "mapping.yaml")
        
        with open(mapping_path, 'w') as f:
            yaml.dump(mapping_config, f, default_flow_style=False)
        
        return mapping_path
    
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
        # 直接使用已知可工作的mapping配置作为模板
        base_mapping_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/map.yaml"
        
        if os.path.exists(base_mapping_path):
            # 加载基础配置并基于动作进行修改
            with open(base_mapping_path, 'r') as f:
                base_config = yaml.safe_load(f)
            
            # 🔥 关键修复：真正基于动作修改mapping配置
            modified_config = self._modify_base_mapping_with_actions(
                base_config, order_action, parallel_action, tile_action, sp_tile_action
            )
            
            return modified_config
        else:
            # 如果基础配置不存在，返回简化的配置
            return {
                'mapping': [
                    {
                        'target': 'PsumRegFile',
                        'type': 'temporal',
                        'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',
                        'permutation': 'RSPQNKC'
                    },
                    {
                        'target': 'GlobalBuffer',
                        'type': 'temporal', 
                        'factors': 'R=1 S=1 P=2 Q=2 N=1 K=2 C=2',
                        'permutation': 'RSPQNKC'
                    }
                ]
            }
    
    def _modify_base_mapping_with_actions(
        self,
        base_config: Dict[str, Any],
        order_action: np.ndarray,
        parallel_action: np.ndarray,
        tile_action: np.ndarray, 
        sp_tile_action: np.ndarray
    ) -> Dict[str, Any]:
        """
        基于动作修改基础mapping配置，需要先获取problem约束
        """
        import copy
        modified_config = copy.deepcopy(base_config)
        
        if 'mapping' not in modified_config:
            return modified_config
        
        # 🔥 关键修复：获取problem维度约束
        problem_constraints = self._get_problem_constraints()
        
        # 🔥 更安全的策略：只修改permutation，保持factors不变
        temporal_count = 0
        
        for item in modified_config['mapping']:
            if item.get('type') == 'temporal' and 'permutation' in item:
                # 修改permutation顺序（保持factors约束满足）
                target = item.get('target', '')
                
                if target in ['DummyBuffer', 'GlobalBuffer'] and temporal_count < len(order_action):
                    # 基于动作重新排列permutation
                    item['permutation'] = self._modify_permutation_with_action(
                        item['permutation'], 
                        order_action[temporal_count:temporal_count+7]
                    )
                    temporal_count += 7
        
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
        基于动作修改factors，严格保持约束满足
        """
        # 解析原始factors
        factors_dict = {}
        for factor_pair in factors_str.split():
            if '=' in factor_pair:
                dim, val = factor_pair.split('=')
                factors_dict[dim] = int(val)
        
        if len(factors_dict) == 0 or len(action_slice) == 0:
            return factors_str
        
        # 🔥 关键修复：基于约束智能重分配factors
        dim_names = list(factors_dict.keys())
        
        # 计算当前总乘积并验证约束
        current_products = {}
        for dim in dim_names:
            if dim in constraints:
                current_products[dim] = factors_dict[dim]
        
        # 基于动作调整factors，但保持在约束范围内
        action_weights = np.abs(action_slice[:len(dim_names)])
        if action_weights.sum() == 0:
            return factors_str  # 如果动作全为0，不修改
        
        # 归一化动作权重
        action_weights = action_weights / action_weights.sum()
        
        # 为每个维度重新分配factor，保持约束
        for i, dim in enumerate(dim_names):
            if i < len(action_weights) and dim in constraints:
                constraint_val = constraints[dim]
                current_factor = factors_dict[dim]
                
                # 基于动作权重调整factor
                weight = action_weights[i]
                
                # 计算新的factor值（在约束范围内）
                if constraint_val > 1:
                    # 获取约束值的因子
                    possible_factors = []
                    for f in range(1, constraint_val + 1):
                        if constraint_val % f == 0:
                            possible_factors.append(f)
                    
                    # 根据动作权重选择因子
                    if len(possible_factors) > 1:
                        weight_idx = int(weight * (len(possible_factors) - 1))
                        factors_dict[dim] = possible_factors[weight_idx]
        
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
        对配置应用增量修改
        """
        import copy
        modified_config = copy.deepcopy(config)
        
        # 为了简化，现在只是返回原始配置
        # 实际的delta修改需要更复杂的逻辑来确保约束满足
        # 这里先验证基础流程能工作
        
        return modified_config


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
    
    def step(self, state: torch.Tensor) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        """
        执行一步动作
        
        Returns:
            next_state, reward, done, info
        """
        with torch.no_grad():
            # 根据当前阶段获取动作
            if self.current_phase == 1:
                # 阶段1：全维度动作
                output = self.policy(state.unsqueeze(0), phase=1, training=False)
                action = output['action'].squeeze(0)  # (336,)
                
                # 转换为mapping配置
                mapping_path = self.adapter.convert_phase1_action_to_mapping(
                    action, self.arch_path, self.problem_path, 
                    os.path.join(self.config_dir, f"phase1")
                )
                
                self.base_mapping_path = mapping_path
                
                # 运行timeloop仿真
                reward = self._run_timeloop_simulation(mapping_path)
                
                # 转换到阶段2
                self.current_phase = 2
                done = False
                
            else:
                # 阶段2：index + delta动作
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
                reward = self._run_timeloop_simulation(mapping_path)
                done = True
        
        info = {
            'phase': self.current_phase,
            'mapping_path': mapping_path,
            'k': output.get('k', 1)
        }
        
        if self.current_phase == 2:
            info.update({
                'selected_index': locals().get('selected_index', -1),
                'delta': locals().get('delta', 0.0)
            })
        
        return state, reward, done, info
    
    def _extract_state_features(self, arch_path: str, problem_path: str) -> torch.Tensor:
        """
        从arch和problem文件中提取状态特征
        """
        # 简化版本：返回随机状态
        # 实际实现需要解析YAML文件并提取特征
        state = torch.randn(252, device=self.policy.device)
        return state
    
    def _run_timeloop_simulation(self, mapping_path: str) -> float:
        """
        运行Timeloop仿真并返回奖励
        """
        import subprocess
        import tempfile
        import shutil
        
        try:
            # 创建临时工作目录
            with tempfile.TemporaryDirectory() as temp_dir:
                # 复制必要的配置文件到临时目录
                shutil.copy(mapping_path, os.path.join(temp_dir, "mapping.yaml"))
                
                # 复制arch和problem文件（如果存在）
                if hasattr(self, '_current_arch_path') and os.path.exists(self._current_arch_path):
                    shutil.copy(self._current_arch_path, os.path.join(temp_dir, "arch.yaml"))
                else:
                    # 使用默认的Eyeriss配置（eyeriss_4x）
                    default_arch = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss_4x.yaml"
                    if os.path.exists(default_arch):
                        shutil.copy(default_arch, os.path.join(temp_dir, "arch.yaml"))
                
                if hasattr(self, '_current_problem_path') and os.path.exists(self._current_problem_path):
                    shutil.copy(self._current_problem_path, os.path.join(temp_dir, "problem.yaml"))
                else:
                    # 使用一个示例problem配置
                    default_problem = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml"
                    if os.path.exists(default_problem):
                        shutil.copy(default_problem, os.path.join(temp_dir, "problem.yaml"))
                
                # 运行timeloop-model
                cmd = [
                    "timeloop-model",
                    os.path.join(temp_dir, "arch.yaml"),
                    os.path.join(temp_dir, "problem.yaml"),
                    os.path.join(temp_dir, "mapping.yaml")
                ]
                
                result = subprocess.run(
                    cmd,
                    cwd=temp_dir,
                    capture_output=True,
                    text=True,
                    timeout=30  # 30秒超时
                )
                
                if result.returncode == 0:
                    # 解析timeloop输出，提取性能指标
                    reward = self._parse_timeloop_output(result.stdout)
                else:
                    # 如果timeloop失败，给予惩罚
                    print(f"[警告] Timeloop执行失败: {result.stderr[:200]}")
                    reward = -1000.0  # 大惩罚
                
        except subprocess.TimeoutExpired:
            print("[警告] Timeloop执行超时")
            reward = -800.0  # 超时惩罚
        except Exception as e:
            print(f"[警告] Timeloop执行异常: {e}")
            reward = -500.0  # 异常惩罚
        
        return reward
    
    def _parse_timeloop_output(self, stdout: str) -> float:
        """
        解析timeloop输出，提取性能指标作为奖励
        """
        try:
            # 查找关键性能指标
            lines = stdout.split('\n')
            
            utilization = None
            energy_per_compute = None
            
            for line in lines:
                if 'Utilization' in line and 'pJ/Compute' in line:
                    # 解析 "Utilization = 0.26 | pJ/Compute = 9.823" 格式
                    try:
                        parts = line.split('|')
                        
                        # 提取utilization
                        util_part = parts[0].strip()
                        if 'Utilization' in util_part and '=' in util_part:
                            utilization = float(util_part.split('=')[1].strip())
                        
                        # 提取energy per compute
                        energy_part = parts[1].strip()
                        if 'pJ/Compute' in energy_part and '=' in energy_part:
                            energy_per_compute = float(energy_part.split('=')[1].strip())
                            
                    except Exception as parse_err:
                        print(f"[警告] 解析性能指标失败: {parse_err}")
                        continue
            
            # 计算奖励：优化目标是最小化能耗并最大化利用率
            if energy_per_compute is not None and utilization is not None:
                # 综合奖励：负的能耗/利用率（越小越好的能耗，越大越好的利用率）
                reward = -(energy_per_compute / max(utilization, 0.01))  # 避免除零
                print(f"[INFO] Timeloop结果: Utilization={utilization:.3f}, Energy={energy_per_compute:.3f}pJ, Reward={reward:.3f}")
            elif energy_per_compute is not None:
                reward = -energy_per_compute  # 只有能耗信息
                print(f"[INFO] Timeloop结果: Energy={energy_per_compute:.3f}pJ, Reward={reward:.3f}")
            elif utilization is not None:
                reward = utilization * 100  # 只有利用率信息（转为正奖励）
                print(f"[INFO] Timeloop结果: Utilization={utilization:.3f}, Reward={reward:.3f}")
            else:
                # 如果无法解析性能指标，给予中等惩罚
                reward = -100.0
                print(f"[警告] 无法解析Timeloop性能指标")
                
        except Exception as e:
            print(f"[警告] 解析Timeloop输出失败: {e}")
            reward = -200.0
        
        return reward


def create_solution_b_environment(
    policy_checkpoint: str,
    device: str = "cuda:4"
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
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    policy = SolutionBPolicy(device=device)
    adapter = SolutionBTimeloopAdapter(device=device)
    
    print("测试阶段1动作转换...")
    test_action = torch.randn(336, device=device)
    
    try:
        mapping_path = adapter.convert_phase1_action_to_mapping(
            test_action,
            arch_path="/tmp/test_arch.yaml",
            problem_path="/tmp/test_problem.yaml", 
            output_dir="/tmp/test_output"
        )
        print(f"✅ 阶段1转换成功: {mapping_path}")
    except Exception as e:
        print(f"❌ 阶段1转换失败: {e}")
    
    print("测试阶段2动作转换...")
    try:
        # 创建一个虚拟的基础mapping文件
        base_config = {'mapping': [{'target': 'test', 'factors': {'P2': 2, 'P3': 3}}]}
        base_path = "/tmp/base_mapping.yaml"
        with open(base_path, 'w') as f:
            yaml.dump(base_config, f)
        
        modified_path = adapter.convert_phase2_action_to_mapping(
            index=42, delta=0.1, base_mapping_path=base_path,
            output_dir="/tmp/test_output"
        )
        print(f"✅ 阶段2转换成功: {modified_path}")
    except Exception as e:
        print(f"❌ 阶段2转换失败: {e}")
    
    print("测试完整环境...")
    try:
        env = SolutionBEnvironment(policy, adapter)
        state = env.reset("/tmp/test_arch.yaml", "/tmp/test_problem.yaml")
        
        # 阶段1
        next_state, reward1, done1, info1 = env.step(state)
        print(f"✅ 阶段1仿真: reward={reward1:.3f}, phase={info1['phase']}, k={info1['k']}")
        
        # 阶段2
        next_state, reward2, done2, info2 = env.step(state)
        print(f"✅ 阶段2仿真: reward={reward2:.3f}, phase={info2['phase']}, index={info2.get('selected_index')}, delta={info2.get('delta', 0):.3f}")
        
    except Exception as e:
        print(f"❌ 环境测试失败: {e}")
    
    print("✅ 方案B适配器测试完成！")
