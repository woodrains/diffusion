import os
import sys
import shutil
import numpy as np
import yaml
import tempfile
import copy
from typing import Optional, Sequence, Dict, Any, Tuple

# 添加项目路径
sys.path.append('/root/GRL-tensortuing/experiment930')

# 使用统一的组件
from utils.prime_registry import get_prime_registry
from runner.timeloop_runner import CachedTimeloopRunner
from reward.reward_fn import get_reward_function

# 保持对原始TimeloopEnv的兼容性
EYR_ROOT = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_ROOT not in sys.path:
    sys.path.append(EYR_ROOT)

try:
    from timeloop_env import TimeloopEnv  # type: ignore
except ImportError:
    TimeloopEnv = None  # 降级处理


class EnhancedEyerissOutputAdapter:
    """
    增强版 Eyeriss 输出适配器，与改进的 QGPO 管道保持一致：
    - 使用统一的 PrimeRegistry 进行因子管理
    - 集成 CachedTimeloopRunner 进行严谨的仿真
    - 支持多种约束验证和修复策略
    - 提供标准化的奖励计算接口
    """

    def __init__(self, 
                 in_config_dir: str, 
                 arch_file: str = "arch", 
                 use_sparse: bool = False, 
                 density: Optional[dict] = None,
                 device: str = "cpu",
                 enable_cache: bool = True):
        self.in_config_dir = in_config_dir
        self.arch_file = arch_file
        self.use_sparse = use_sparse
        self.density = density if density is not None else {"Weights": 1, "Inputs": 1, "Outputs": 1}
        self.device = device
        self.enable_cache = enable_cache
        
        # 使用统一的组件
        self.prime_registry = get_prime_registry()
        self.reward_function = get_reward_function(mode="multi_objective", normalization="log_scale")
        
        # 保持向后兼容
        self._tle = None
        if TimeloopEnv is not None:
            try:
                self._tle = TimeloopEnv(
                    config_path="./tmp/ignore",
                    in_config_dir=self.in_config_dir,
                    arch_file=self.arch_file,
                    debug=False,
                    use_sparse=self.use_sparse,
                    density=self.density,
                )
            except Exception as e:
                print(f"警告：TimeloopEnv 初始化失败，使用降级模式: {e}")
                
        # 缓存文件路径
        self.cache_file = "/tmp/soter_baseline_cache.json"

    def write_configs_for_solution(
        self,
        workdir: str,
        dimension: Sequence[int],
        final_trg_seq: np.ndarray,
        problem_override_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        改进版配置生成，支持严谨的约束验证和修复
        
        返回：
        {
            'mapping_path': str,
            'metrics': dict,
            'reward': float,
            'is_valid': bool
        }
        """
        os.makedirs(workdir, exist_ok=True)
        
        # 1. 规范化 final_trg_seq 形状
        sol = self._normalize_solution_shape(final_trg_seq)
        
        # 2. 解析问题维度约束
        dimension_use, override_vals = self._parse_dimension_constraints(dimension, problem_override_path)
        
        # 3. 使用统一的 PrimeRegistry 进行因子管理
        dimension_factors = self._compute_dimension_factors(dimension_use)
        
        # 4. 扩展和修复解空间
        sol_expanded = self._expand_and_repair_solution(sol, dimension_factors)
        
        # 5. 应用约束验证和合法性修复
        sol_repaired = self._apply_constraint_validation(sol_expanded, dimension_factors)
        
        # 6. 生成配置文件
        configs = self._generate_timeloop_configs(dimension_use, sol_repaired, override_vals)
        
        # 7. 写入文件并运行 Timeloop 仿真
        self._write_yaml_files(workdir, configs['arch'], configs['problem'], configs['mapping'])
        
        # 8. 使用统一的 TimeloopRunner 进行仿真和奖励计算
        return self._run_simulation_and_compute_reward(workdir)
    
    def _normalize_solution_shape(self, final_trg_seq: np.ndarray) -> np.ndarray:
        """规范化解的形状"""
        if final_trg_seq.ndim == 3 and final_trg_seq.shape[0] == 1:
            sol = final_trg_seq[0]
        elif final_trg_seq.ndim == 2:
            sol = final_trg_seq
        else:
            raise ValueError(f"final_trg_seq 形状不支持: {final_trg_seq.shape}")
        return sol.astype(np.int32)
    
    def _parse_dimension_constraints(self, dimension: Sequence[int], problem_override_path: Optional[str]) -> Tuple[list, dict]:
        """解析维度约束，优先使用 problem_override"""
        override_vals = {}
        if problem_override_path is not None and os.path.exists(problem_override_path):
            with open(problem_override_path, "r") as f:
                override = yaml.safe_load(f)
            
            keys = ['N','K','C','P','Q','R','S','Wstride','Hstride','Wdilation','Hdilation']
            if isinstance(override, dict) and 'problem' in override:
                p = override['problem']
                if 'instance' in p and isinstance(p['instance'], dict):
                    for k in keys:
                        if k in p['instance']:
                            override_vals[k] = p['instance'][k]
                else:
                    for k in keys:
                        if k in p:
                            override_vals[k] = p[k]
        
        if all(k in override_vals for k in ['N','K','C','P','Q','R','S']):
            dimension_use = [int(override_vals['N']), int(override_vals['K']), int(override_vals['C']),
                             int(override_vals['P']), int(override_vals['Q']), int(override_vals['R']), int(override_vals['S'])]
        else:
            dimension_use = list(dimension)
            
        return dimension_use, override_vals
    
    def _compute_dimension_factors(self, dimension_use: list) -> Dict[str, Dict[int, int]]:
        """使用统一的 PrimeRegistry 计算维度因子"""
        dim_notes = ['N','K','C','P','Q','R','S']
        dimension_factors = {}
        
        for note, val in zip(dim_notes, dimension_use):
            factors = self.prime_registry.factorize_dimension_value(val)
            dimension_factors[note] = factors
            
        return dimension_factors
    
    def _expand_and_repair_solution(self, sol: np.ndarray, dimension_factors: Dict[str, Dict[int, int]]) -> np.ndarray:
        """扩展解空间并修复到统一的因子表示"""
        # 计算需要的素因子数量
        all_primes = set()
        for factors in dimension_factors.values():
            all_primes.update(factors.keys())
        
        primes_sorted = sorted(all_primes)
        prime_to_idx = {p: i for i, p in enumerate(primes_sorted)}
        num_primes = len(primes_sorted)
        
        # 扩展解空间：[order, tile_factors..., parallel, sp_tile_factors...]
        required_len = 1 + num_primes + 1 + num_primes  # order + tiles + parallel + sp_tiles
        
        if sol.shape[1] < required_len:
            expanded = np.zeros((sol.shape[0], required_len), dtype=np.int32)
            
            # 保留原有数据
            copy_len = min(sol.shape[1], required_len)
            expanded[:, :copy_len] = sol[:, :copy_len]
            
            # 如果原始解是16维的老格式，则做智能映射
            if sol.shape[1] == 16 and num_primes <= 7:
                # order保持不变
                expanded[:, 0] = sol[:, 0]
                
                # 映射tile因子 (原始 sol[:, 1:8] -> expanded[:, 1:1+num_primes])
                for i, prime in enumerate(primes_sorted[:min(7, num_primes)]):
                    if i + 1 < sol.shape[1]:
                        expanded[:, 1 + prime_to_idx[prime]] = sol[:, 1 + i]
                
                # 映射parallel (原始 sol[:, 8] -> expanded[:, 1+num_primes])
                if sol.shape[1] > 8:
                    expanded[:, 1 + num_primes] = sol[:, 8]
                
                # 映射sp_tile因子 (原始 sol[:, 9:16] -> expanded[:, 2+num_primes:])
                for i, prime in enumerate(primes_sorted[:min(7, num_primes)]):
                    if 9 + i < sol.shape[1]:
                        expanded[:, 2 + num_primes + prime_to_idx[prime]] = sol[:, 9 + i]
            
            sol = expanded
            
        return sol
    
    def _apply_constraint_validation(self, sol: np.ndarray, dimension_factors: Dict[str, Dict[int, int]]) -> np.ndarray:
        """应用约束验证和合法性修复"""
        dim_notes = ['N','K','C','P','Q','R','S']
        
        # 获取buffer层级信息
        if self._tle is not None:
            num_levels = self._tle.get_num_buffer_levels()
        else:
            num_levels = 6  # Eyeriss默认层级数
            
        steps_per_level = 7
        
        # 确保行数对齐
        required_rows = num_levels * steps_per_level
        if sol.shape[0] < required_rows:
            padded = np.zeros((required_rows, sol.shape[1]), dtype=np.int32)
            padded[:sol.shape[0], :] = sol
            sol = padded
        
        # 修复order序列：每层7步强制为0..6
        for level in range(num_levels):
            start = level * steps_per_level
            sol[start:start+steps_per_level, 0] = np.arange(steps_per_level, dtype=np.int32)
        
        # 应用因子约束修复
        sol = self._repair_factors_with_constraints(sol, dimension_factors)
        
        return sol
    
    def _repair_factors_with_constraints(self, sol: np.ndarray, dimension_factors: Dict[str, Dict[int, int]]) -> np.ndarray:
        """使用 PrimeRegistry 修复因子约束"""
        dim_notes = ['N','K','C','P','Q','R','S']
        primes = self.prime_registry.get_primes()
        
        if self._tle is not None:
            num_levels = self._tle.get_num_buffer_levels()
        else:
            num_levels = 6
            
        steps_per_level = 7
        
        # 对每个层级应用修复
        for level in range(num_levels):
            start = level * steps_per_level
            end = start + steps_per_level
            
            # 清零非最后层的因子，仅在最后层分配
            if level < num_levels - 1:
                # 非最后层：清零所有tile和sp_tile因子
                sol[start:end, 1:1+len(primes)] = 0  # tile factors
                sol[start:end, 2+len(primes):2+2*len(primes)] = 0  # sp_tile factors
            else:
                # 最后层：分配真实的维度因子
                for i in range(min(steps_per_level, len(dim_notes))):
                    dim_note = dim_notes[i]
                    if dim_note in dimension_factors:
                        factors = dimension_factors[dim_note]
                        
                        # 使用 PrimeRegistry 修复因子
                        action_values = sol[start + i, 1:1+len(primes)].astype(np.float32)
                        constraint_val = self._get_dimension_value(dim_note, dimension_factors)
                        
                        repaired_factors = self.prime_registry.clip_and_repair_factors(
                            action_values, constraint_val, max_slots=len(primes)
                        )
                        
                        # 写回修复后的因子
                        sol[start + i, 1:1+len(repaired_factors)] = repaired_factors
        
        return sol
    
    def _get_dimension_value(self, dim_note: str, dimension_factors: Dict[str, Dict[int, int]]) -> int:
        """从因子字典重构维度值"""
        if dim_note not in dimension_factors:
            return 1
        
        factors = dimension_factors[dim_note]
        value = 1
        for prime, count in factors.items():
            value *= (prime ** count)
        return value
    
    def _generate_timeloop_configs(self, dimension_use: list, sol: np.ndarray, override_vals: dict) -> Dict[str, dict]:
        """生成 Timeloop 配置文件，基于Soter原始逻辑"""
        if self._tle is not None:
            try:
                # 使用原始 TimeloopEnv 的精确逻辑
                arch, problem, mapping = self._tle.get_configs(dimension_use, sol)
                
                # 🔥 严格RL原则：不修复非法mapping，让policy通过负reward学习约束
                if not self._validate_mapping_constraints(mapping, dimension_use):
                    print("警告：原始TimeloopEnv生成的mapping不满足约束，保持原样让Timeloop失败以产生学习信号")
                    # 不进行修复！让非法mapping直接进入Timeloop，通过失败和负reward让policy学习
                
            except Exception as e:
                print(f"警告：TimeloopEnv配置生成失败: {e}")
                arch = copy.deepcopy(self._tle.arch) if hasattr(self._tle, 'arch') else {}
                problem = self._generate_problem_config_soter_style(dimension_use)
                mapping = self._generate_soter_style_mapping(dimension_use, sol)
        else:
            # 降级模式：使用Soter风格的配置生成
            arch, problem, mapping = self._generate_minimal_configs(dimension_use, sol)
        
        # 应用 problem_override 中的非维度参数
        if override_vals:
            for k, v in override_vals.items():
                if k not in ['N','K','C','P','Q','R','S']:
                    if 'problem' not in problem:
                        problem['problem'] = {}
                    if 'instance' not in problem['problem']:
                        problem['problem']['instance'] = {}
                    problem['problem']['instance'][k] = int(v)
        
        return {'arch': arch, 'problem': problem, 'mapping': mapping}
    
    def _validate_mapping_constraints(self, mapping: dict, dimension_use: list) -> bool:
        """验证mapping是否满足维度约束"""
        if 'mapping' not in mapping:
            return False
            
        dim_notes = ['R','S','P','Q','N','K','C']
        expected_values = {note: val for note, val in zip(dim_notes, dimension_use)}
        
        # 计算每个维度在所有层级上的因子乘积
        dimension_products = {note: 1 for note in dim_notes}
        
        for item in mapping['mapping']:
            if 'factors' not in item:
                continue
                
            factors_dict = self._parse_factors_string(item['factors'])
            for note in dim_notes:
                if note in factors_dict:
                    dimension_products[note] *= factors_dict[note]
        
        # 检查是否匹配期望值
        for note in dim_notes:
            if dimension_products[note] != expected_values[note]:
                print(f"   维度{note}: 期望={expected_values[note]}, 实际乘积={dimension_products[note]}")
                return False
        
        return True
    
    def _generate_soter_style_mapping(self, dimension_use: list, sol: np.ndarray) -> dict:
        """基于真实Soter成功案例生成有效mapping"""
        dim_notes = ['N','K','C','P','Q','R','S']
        dim_values = {note: val for note, val in zip(dim_notes, dimension_use)}
        
        # Eyeriss层次结构（从底层到顶层）
        mapping = []
        
        # 1. PsumRegFile (最底层，容量16)：只保存小的factors
        mapping.extend([
            {
                'target': 'PsumRegFile',
                'type': 'temporal', 
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',  # 极小factors避免容量溢出
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'PsumRegFile',
                'type': 'datatype',
                'bypass': ['Weights', 'Inputs'],
                'keep': ['Outputs']
            }
        ])
        
        # 2. WeightRegFile (容量192)
        mapping.extend([
            {
                'target': 'WeightRegFile',
                'type': 'temporal',
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'WeightRegFile',
                'type': 'datatype',
                'bypass': ['Inputs', 'Outputs'],
                'keep': ['Weights']
            }
        ])
        
        # 3. InputRegFile (容量12)
        mapping.extend([
            {
                'target': 'InputRegFile',
                'type': 'temporal',
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'InputRegFile',
                'type': 'datatype',
                'bypass': ['Weights', 'Outputs'],
                'keep': ['Inputs']
            }
        ])
        
        # 4. DummyBuffer (PE level，支持spatial)
        mapping.extend([
            {
                'target': 'DummyBuffer',
                'type': 'temporal',
                'factors': f'R={min(dim_values["R"], 4)} S={min(dim_values["S"], 4)} P=1 Q=1 N=1 K={min(dim_values["K"], 8)} C={min(dim_values["C"], 4)}',
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'DummyBuffer',
                'type': 'spatial',
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',  # spatial保持简单
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'DummyBuffer',
                'type': 'datatype',
                'bypass': ['Inputs', 'Weights', 'Outputs'],
                'keep': []
            }
        ])
        
        # 5. GlobalBuffer (大容量131072)
        remaining_R = max(1, dim_values['R'] // min(dim_values["R"], 4))
        remaining_S = max(1, dim_values['S'] // min(dim_values["S"], 4))
        remaining_K = max(1, dim_values['K'] // min(dim_values["K"], 8))
        remaining_C = max(1, dim_values['C'] // min(dim_values["C"], 4))
        
        mapping.extend([
            {
                'target': 'GlobalBuffer',
                'type': 'temporal',
                'factors': f'R=1 S=1 P={min(dim_values["P"], 4)} Q={min(dim_values["Q"], 4)} N=1 K=1 C=1',
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'GlobalBuffer', 
                'type': 'spatial',
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'GlobalBuffer',
                'type': 'datatype',
                'bypass': ['Weights'],
                'keep': ['Inputs', 'Outputs']
            }
        ])
        
        # 6. DRAM (无限容量)：分配所有剩余factors
        remaining_P = max(1, dim_values['P'] // min(dim_values["P"], 4))
        remaining_Q = max(1, dim_values['Q'] // min(dim_values["Q"], 4))
        
        mapping.extend([
            {
                'target': 'DRAM',
                'type': 'temporal',
                'factors': f'R={remaining_R} S={remaining_S} P={remaining_P} Q={remaining_Q} N={dim_values["N"]} K={remaining_K} C={remaining_C}',
                'permutation': 'RSPQNKC'
            },
            {
                'target': 'DRAM',
                'type': 'datatype',
                'keep': ['Inputs', 'Outputs', 'Weights']
            }
        ])
        
        return {'mapping': mapping}
    
    def _generate_factors_string(self, dim_factors: dict) -> str:
        """生成Timeloop factors字符串格式"""
        # 按RSPQNKC顺序（Timeloop标准顺序）
        order = ['R','S','P','Q','N','K','C']  
        factors = []
        for note in order:
            value = dim_factors.get(note, 1)
            factors.append(f'{note}={value}')
        return ' '.join(factors)
    
    def _get_tp_sp_tile_size_soter_style(self, dim_value: dict, sp_dim: set, sp_dim_value: dict, temporal: bool) -> str:
        """按Soter风格生成factors字符串"""
        dim_notes = ['R','S','P','Q','N','K','C']
        series = []
        
        for note in dim_notes:
            if note in dim_value:
                if temporal:
                    if note not in sp_dim:
                        # temporal only
                        value = dim_value[note]
                    else:
                        # temporal part of spatial dimension
                        sp_value = sp_dim_value.get(note, 1)
                        value = max(1, dim_value[note] // sp_value)
                else:
                    # spatial factors
                    if note not in sp_dim:
                        value = 1
                    else:
                        value = sp_dim_value.get(note, 1)
                
                series.append(f'{note}={value}')
            else:
                series.append(f'{note}=1')
        
        return ' '.join(series)
    
    def _generate_problem_config_soter_style(self, dimension_use: list) -> dict:
        """按Soter风格生成problem配置"""
        dim_notes = ['N','K','C','P','Q','R','S']
        
        # 基础problem结构
        problem = {
            'problem': {
                'shape': 'cnn-layer',
                'instance': {}
            }
        }
        
        # 填入维度值（使用Soter的维度映射）
        timeloop_mapping = {'N': 'N', 'K': 'K', 'C': 'C', 'P': 'P', 'Q': 'Q', 'R': 'R', 'S': 'S'}
        
        for note, val in zip(dim_notes, dimension_use):
            timeloop_note = timeloop_mapping[note]
            problem['problem']['instance'][timeloop_note] = int(val)
        
        # 添加默认stride和dilation
        problem['problem']['instance'].update({
            'Wstride': 1, 'Hstride': 1,
            'Wdilation': 1, 'Hdilation': 1
        })
        
        return problem
    
    def _fix_mapping_factors(self, mapping: dict, dimension_use: list) -> dict:
        """修复mapping中的因子分配，确保满足维度约束"""
        dim_notes = ['R','S','P','Q','N','K','C']
        dim_values = {note: val for note, val in zip(dim_notes, dimension_use)}
        
        # 创建修复后的mapping
        fixed_mapping = mapping.copy()
        
        if 'mapping' not in fixed_mapping:
            return fixed_mapping
            
        # 检查每个mapping项并修复factors
        for item in fixed_mapping['mapping']:
            if 'factors' not in item:
                continue
                
            # 解析现有factors字符串
            factors_str = item['factors']
            factors_dict = self._parse_factors_string(factors_str)
            
            # 对每个维度，确保乘积等于约束值
            for dim_note in dim_notes:
                if dim_note in factors_dict and dim_note in dim_values:
                    expected_val = dim_values[dim_note]
                    current_val = factors_dict[dim_note]
                    
                    # 如果当前值不匹配，修复为期望值
                    if current_val != expected_val:
                        factors_dict[dim_note] = expected_val
            
            # 重构factors字符串
            item['factors'] = self._build_factors_string(factors_dict)
        
        return fixed_mapping
    
    def _parse_factors_string(self, factors_str: str) -> Dict[str, int]:
        """解析factors字符串为字典"""
        factors = {}
        parts = factors_str.split()
        for part in parts:
            if '=' in part:
                dim, val = part.split('=')
                factors[dim] = int(val)
        return factors
    
    def _build_factors_string(self, factors_dict: Dict[str, int]) -> str:
        """构建factors字符串"""
        dim_order = ['R','S','P','Q','N','K','C']
        parts = []
        for dim in dim_order:
            if dim in factors_dict:
                parts.append(f"{dim}={factors_dict[dim]}")
        return ' '.join(parts)
    
    def _generate_minimal_configs(self, dimension_use: list, sol: np.ndarray) -> Tuple[dict, dict, dict]:
        """降级模式：生成满足约束的最小配置"""
        dim_notes = ['N','K','C','P','Q','R','S']
        R, S, P, Q, N, K, C = dimension_use
        
        # 最小arch配置（简化的Eyeriss）
        arch = {
            'architecture': {
                'version': '0.3',
                'subtree': [
                    {
                        'name': 'system',
                        'attributes': {'technology': '32nm'},
                        'subtree': [
                            {
                                'name': 'DummyBuffer',
                                'class': 'smartbuffer_SRAM',
                                'attributes': {'memory_depth': 1024, 'memory_width': 8, 'n_banks': 1}
                            }
                        ]
                    }
                ]
            }
        }
        
        # problem配置
        problem = {
            'problem': {
                'shape': 'cnn-layer',
                'instance': {
                    'R': int(R), 'S': int(S), 'P': int(P), 'Q': int(Q),
                    'N': int(N), 'K': int(K), 'C': int(C),
                    'Wstride': 1, 'Hstride': 1, 'Wdilation': 1, 'Hdilation': 1
                }
            }
        }
        
        # 满足约束的mapping配置：将所有维度分配到一个层级
        mapping = {
            'mapping': [
                {
                    'target': 'DummyBuffer',
                    'type': 'temporal',
                    'factors': f'R={R} S={S} P={P} Q={Q} N={N} K={K} C={C}',
                    'permutation': 'RSPQNKC'
                }
            ]
        }
        
        return arch, problem, mapping
    
    def _run_simulation_and_compute_reward(self, workdir: str) -> Dict[str, Any]:
        """运行仿真并计算奖励"""
        try:
            # 创建 TimeloopRunner
            if self.enable_cache:
                runner = CachedTimeloopRunner(
                    workdir=workdir,
                    timeout_seconds=60,
                    cache_file=self.cache_file,
                    force_conda_env="rtl_pilot"
                )
            else:
                runner = CachedTimeloopRunner(
                    workdir=workdir,
                    timeout_seconds=60,
                    force_conda_env="rtl_pilot"
                )
            
            # 运行仿真
            metrics = runner.run()
            
            # 计算奖励
            reward_result = self.reward_function.compute_reward(metrics, is_valid=True)
            
            return {
                'mapping_path': os.path.join(workdir, 'map.yaml'),
                'metrics': metrics,
                'reward': reward_result['reward'],
                'reward_components': reward_result,
                'is_valid': True,
                'cache_stats': runner.get_cache_stats() if hasattr(runner, 'get_cache_stats') else {}
            }
            
        except Exception as e:
            print(f"警告：Timeloop仿真失败: {e}")
            return {
                'mapping_path': os.path.join(workdir, 'map.yaml'),
                'metrics': {},
                'reward': -1000.0,  # 失败惩罚
                'reward_components': {},
                'is_valid': False,
                'error': str(e)
            }

    @staticmethod
    def _write_yaml_files(workdir: str, arch: dict, problem: dict, mapping: dict, write_sparse: bool = False) -> None:
        """写入YAML配置文件"""
        with open(os.path.join(workdir, 'arch.yaml'), 'w') as f:
            yaml.dump(arch, f, default_flow_style=False)
        with open(os.path.join(workdir, 'problem.yaml'), 'w') as f:
            yaml.dump(problem, f, default_flow_style=False)
        with open(os.path.join(workdir, 'map.yaml'), 'w') as f:
            yaml.dump(mapping, f, default_flow_style=False)
            
        if write_sparse:
            # 调用方若需要 sparse.yaml，应当已复制
            pass
    
    def evaluate_baseline_performance(self, 
                                    dimension: Sequence[int],
                                    final_trg_seq: np.ndarray, 
                                    problem_override_path: Optional[str] = None,
                                    num_runs: int = 1) -> Dict[str, Any]:
        """评估基线性能，支持多次运行求平均"""
        results = []
        
        for run_idx in range(num_runs):
            with tempfile.TemporaryDirectory() as temp_dir:
                result = self.write_configs_for_solution(
                    temp_dir, dimension, final_trg_seq, problem_override_path
                )
                results.append(result)
        
        # 计算平均指标
        if results and results[0]['is_valid']:
            avg_metrics = {}
            metric_keys = ['cycles', 'energy', 'edp', 'utilization', 'energy_per_compute']
            
            for key in metric_keys:
                valid_values = [r['metrics'].get(key, 0) for r in results if r['is_valid'] and key in r['metrics']]
                if valid_values:
                    avg_metrics[key] = np.mean(valid_values)
                    avg_metrics[f'{key}_std'] = np.std(valid_values) if len(valid_values) > 1 else 0.0
            
            avg_reward = np.mean([r['reward'] for r in results if r['is_valid']])
            
            return {
                'num_runs': num_runs,
                'success_rate': sum(1 for r in results if r['is_valid']) / num_runs,
                'avg_metrics': avg_metrics,
                'avg_reward': avg_reward,
                'all_results': results
            }
        else:
            return {
                'num_runs': num_runs,
                'success_rate': 0.0,
                'avg_metrics': {},
                'avg_reward': -1000.0,
                'all_results': results
            }


# 向后兼容的别名
EyerissOutputAdapter = EnhancedEyerissOutputAdapter 