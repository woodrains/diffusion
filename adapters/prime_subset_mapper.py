"""
PrimeSubsetMapper: 处理问题特定的素因子到固定7维子集的映射
实现"保守方案"的核心逻辑：统计top-7素因子并构建映射关系
"""
import os
import yaml
import numpy as np
from typing import Dict, List, Tuple, Set
from collections import Counter, defaultdict


class PrimeSubsetMapper:
    """素因子子集映射器"""
    
    def __init__(self, tensor_computations_root: str, target_primes: int = 7):
        """
        Args:
            tensor_computations_root: TensorComputations根目录
            target_primes: 目标素因子数量（保守方案=7）
        """
        self.tc_root = tensor_computations_root
        self.target_primes = target_primes
        
        # 全局素因子统计和映射
        self.global_prime_stats = Counter()
        self.top_primes = []  # 全局top-7素因子
        self.prime_to_idx = {}  # 全局素因子→[0,6]映射
        
        # 每层的素因子映射
        self.layer_mappings = {}  # layer_name -> prime映射信息
        
        # 初始化：扫描所有层并构建全局映射
        self._analyze_all_layers()
    
    def _analyze_all_layers(self):
        """分析所有层的素因子使用情况，构建全局top-7映射"""
        print("[PrimeSubsetMapper] 开始分析所有层的素因子...")
        
        # 扫描所有DNN的problem文件
        for dnn_dir in os.listdir(self.tc_root):
            if not dnn_dir.endswith('_problems'):
                continue
                
            dnn_path = os.path.join(self.tc_root, dnn_dir)
            if not os.path.isdir(dnn_path):
                continue
                
            print(f"  分析 {dnn_dir}...")
            self._analyze_dnn_problems(dnn_path)
        
        # 确定全局top-7素因子
        if self.global_prime_stats:
            self.top_primes = [prime for prime, count in self.global_prime_stats.most_common(self.target_primes)]
            self.prime_to_idx = {prime: idx for idx, prime in enumerate(self.top_primes)}
            
            print(f"[PrimeSubsetMapper] 全局top-{self.target_primes}素因子: {self.top_primes}")
            print(f"[PrimeSubsetMapper] 素因子使用频率: {dict(self.global_prime_stats.most_common(10))}")
        else:
            print("[警告] 未找到任何素因子，使用默认映射")
            self.top_primes = [2, 3, 5, 7, 11, 13, 17]  # 默认前7个素数
            self.prime_to_idx = {prime: idx for idx, prime in enumerate(self.top_primes)}
    
    def _analyze_dnn_problems(self, dnn_path: str):
        """分析单个DNN的所有problem文件"""
        for filename in os.listdir(dnn_path):
            if not filename.endswith('.yaml'):
                continue
                
            layer_path = os.path.join(dnn_path, filename)
            layer_name = filename.replace('.yaml', '')
            
            try:
                with open(layer_path, 'r') as f:
                    problem_config = yaml.safe_load(f)
                
                primes_in_layer = self._extract_primes_from_problem(problem_config)
                
                # 更新全局统计
                for prime in primes_in_layer:
                    self.global_prime_stats[prime] += 1
                
                # 记录层级映射信息
                self.layer_mappings[layer_name] = {
                    'primes': primes_in_layer,
                    'problem_path': layer_path
                }
                
            except Exception as e:
                print(f"[警告] 解析 {layer_path} 失败: {e}")
    
    def _extract_primes_from_problem(self, problem_config: Dict) -> Set[int]:
        """从problem配置中提取所有使用的素因子"""
        primes = set()
        
        try:
            # 检查problem中的直接维度定义
            if 'problem' in problem_config:
                problem = problem_config['problem']
                
                # 从各个维度中提取素因子
                for key, value in problem.items():
                    if isinstance(value, int) and value > 1 and key != 'shape':
                        factors = self._factorize(value)
                        primes.update(factors)
                        # print(f"    {key}={value} -> 素因子: {factors}")
            
            # 检查instance定义（如果存在）
            if 'problem' in problem_config and 'instance' in problem_config['problem']:
                instance = problem_config['problem']['instance']
                
                for key, value in instance.items():
                    if isinstance(value, int) and value > 1:
                        factors = self._factorize(value)
                        primes.update(factors)
                        
        except Exception as e:
            print(f"[警告] 提取素因子失败: {e}")
        
        return primes
    
    def _factorize(self, n: int) -> List[int]:
        """简单的素因子分解"""
        factors = []
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors.append(d)
                n //= d
            d += 1
        if n > 1:
            factors.append(n)
        return factors
    
    def map_layer_to_global(self, layer_name: str) -> Dict:
        """将层特定的素因子映射到全局7维空间"""
        if layer_name not in self.layer_mappings:
            print(f"[警告] 未找到层 {layer_name} 的映射信息")
            return self._create_default_mapping()
        
        layer_primes = self.layer_mappings[layer_name]['primes']
        
        # 构建层内prime→全局index的映射
        layer_to_global = {}
        global_to_layer = {}
        
        for prime in layer_primes:
            if prime in self.prime_to_idx:
                global_idx = self.prime_to_idx[prime]
                layer_to_global[prime] = global_idx
                global_to_layer[global_idx] = prime
        
        # 创建掩码：哪些全局维度在当前层有效
        valid_mask = np.zeros(self.target_primes, dtype=bool)
        for global_idx in global_to_layer.keys():
            valid_mask[global_idx] = True
        
        return {
            'layer_to_global': layer_to_global,
            'global_to_layer': global_to_layer,
            'valid_mask': valid_mask,
            'layer_primes': layer_primes,
            'coverage_ratio': len(layer_to_global) / len(layer_primes) if layer_primes else 0.0
        }
    
    def _create_default_mapping(self) -> Dict:
        """创建默认映射（当层信息缺失时）"""
        return {
            'layer_to_global': {prime: idx for idx, prime in enumerate(self.top_primes)},
            'global_to_layer': {idx: prime for idx, prime in enumerate(self.top_primes)},
            'valid_mask': np.ones(self.target_primes, dtype=bool),
            'layer_primes': set(self.top_primes),
            'coverage_ratio': 1.0
        }
    
    def apply_subset_mask(self, action_336: np.ndarray, layer_name: str) -> np.ndarray:
        """
        将336维动作应用层特定的素因子子集掩码
        
        Args:
            action_336: (336,) 或 (21, 16) 动作向量
            layer_name: 层名称
            
        Returns:
            masked_action: 应用掩码后的动作
        """
        if action_336.shape == (21, 16):
            action_reshaped = action_336.copy()
        else:
            action_reshaped = action_336.reshape(21, 16)
        
        mapping = self.map_layer_to_global(layer_name)
        valid_mask = mapping['valid_mask']
        
        # 对tile维度（1:8）和sp_tile维度（9:16）应用掩码
        # 无效维度设为0或最小值
        for i in range(self.target_primes):
            if not valid_mask[i]:
                action_reshaped[:, 1 + i] = 0  # tile维度
                action_reshaped[:, 9 + i] = 0  # sp_tile维度
        
        return action_reshaped
    
    def get_mapping_info(self, layer_name: str) -> Dict:
        """获取层的映射信息（用于调试和监控）"""
        mapping = self.map_layer_to_global(layer_name)
        return {
            'layer_name': layer_name,
            'valid_primes': len(mapping['global_to_layer']),
            'total_primes': len(mapping['layer_primes']),
            'coverage_ratio': mapping['coverage_ratio'],
            'valid_indices': list(mapping['global_to_layer'].keys()),
            'mapped_primes': list(mapping['global_to_layer'].values())
        }


def test_prime_subset_mapper():
    """测试PrimeSubsetMapper功能"""
    tc_root = "/root/Soter_v4/Soter_v4/Soter/TensorComputations"
    
    print("创建PrimeSubsetMapper...")
    mapper = PrimeSubsetMapper(tc_root)
    
    # 测试几个层的映射
    test_layers = ['_outputs_input.2', '_outputs_input.5', '_outputs_input.8']
    
    for layer in test_layers:
        print(f"\n测试层 {layer}:")
        info = mapper.get_mapping_info(layer)
        print(f"  有效素因子: {info['valid_primes']}/{info['total_primes']}")
        print(f"  覆盖率: {info['coverage_ratio']:.2f}")
        print(f"  映射索引: {info['valid_indices']}")
        print(f"  对应素因子: {info['mapped_primes']}")
        
        # 测试掩码应用
        dummy_action = np.random.randn(21, 16)
        masked_action = mapper.apply_subset_mask(dummy_action, layer)
        print(f"  掩码前后动作范围: {dummy_action.min():.3f}~{dummy_action.max():.3f} -> {masked_action.min():.3f}~{masked_action.max():.3f}")


if __name__ == "__main__":
    test_prime_subset_mapper()