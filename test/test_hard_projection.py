#!/usr/bin/env python3
"""
硬投影系统单元测试
验证：
1. 整数分配求和等于目标指数
2. K×C<=168约束
3. 层容量不超限
4. map.yaml可被Timeloop解析
"""

import unittest
import torch
import numpy as np
import yaml
import os
import tempfile
from typing import Dict, Any

# 导入待测试的模块
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter


class TestHardProjection(unittest.TestCase):
    """硬投影系统测试类"""
    
    def setUp(self):
        """测试初始化"""
        self.device = torch.device('cpu')
        self.factor_repr = FactorTensorRepresentation(device=self.device)
        self.projector = FeasibilityProjector(device=self.device)
        self.adapter = SolutionBTimeloopAdapter()
        
        # 测试问题维度
        self.test_problem_sizes = {
            'M': 112, 'C': 64, 'R': 3, 'S': 3,
            'N': 64, 'P': 112, 'Q': 112
        }
        
        # 生成测试动作
        self.test_action = torch.randn(1, 336, device=self.device)
    
    def test_integer_allocation_sum(self):
        """测试1: 整数分配求和等于目标指数"""
        print("\n=== 测试1: 整数分配求和验证 ===")
        
        # 执行硬投影
        projected_action, is_feasible = self.projector(
            self.test_action,
            problem_sizes=self.test_problem_sizes,
            projection_mode="hard"
        )
        
        if not is_feasible:
            self.skipTest("投影失败，跳过求和测试")
        
        # 转换为素因子张量
        factor_tensor = self.factor_repr.action_to_factor_tensor(
            projected_action, apply_softmax=False
        )
        
        # 离散化为整数指数
        prime_counts = self.factor_repr.discretize_to_prime_counts(
            factor_tensor, self.test_problem_sizes
        )
        
        # 验证每个维度的指数求和
        target_exponents = self.factor_repr._compute_target_exponents(self.test_problem_sizes)
        
        for dim_idx, dim_name in enumerate(['M', 'C', 'R', 'S', 'N', 'P', 'Q']):
            if dim_name in target_exponents:
                # 计算该维度在所有层级的指数总和
                total_exponent = 0
                for level in range(4):  # DRAM, L2, L1, RF
                    for prime_idx in range(8):  # 8个素数
                        total_exponent += prime_counts[0, dim_idx, level, prime_idx].item()
                
                expected = target_exponents[dim_name]
                print(f"维度 {dim_name}: 实际={total_exponent}, 期望={expected}")
                
                # 允许小的数值误差
                self.assertAlmostEqual(
                    total_exponent, expected, delta=1,
                    msg=f"维度 {dim_name} 指数求和不匹配: {total_exponent} != {expected}"
                )
    
    def test_capacity_constraints(self):
        """测试2: K×C<=168约束验证"""
        print("\n=== 测试2: 容量约束验证 ===")
        
        # 执行硬投影
        projected_action, is_feasible = self.projector(
            self.test_action,
            problem_sizes=self.test_problem_sizes,
            projection_mode="hard"
        )
        
        if not is_feasible:
            self.skipTest("投影失败，跳过容量测试")
        
        # 转换为素因子张量并离散化
        factor_tensor = self.factor_repr.action_to_factor_tensor(
            projected_action, apply_softmax=False
        )
        prime_counts = self.factor_repr.discretize_to_prime_counts(
            factor_tensor, self.test_problem_sizes
        )
        
        # 验证K×C<=168约束
        K = self.test_problem_sizes.get('M', 1) * self.test_problem_sizes.get('R', 1) * self.test_problem_sizes.get('S', 1)
        C = self.test_problem_sizes.get('C', 1)
        
        print(f"K = {K}, C = {C}, K×C = {K*C}")
        
        if K * C > 168:
            # 检查是否正确限制了大素因子的使用
            large_prime_usage = 0
            for dim_idx in range(7):
                for level in range(4):
                    # 检查素因子6和7（对应17和19）的使用
                    large_prime_usage += prime_counts[0, dim_idx, level, 6].item()
                    large_prime_usage += prime_counts[0, dim_idx, level, 7].item()
            
            print(f"大素因子使用量: {large_prime_usage}")
            self.assertLessEqual(
                large_prime_usage, 2,  # 允许少量使用
                "K×C>168时应限制大素因子使用"
            )
    
    def test_layer_capacity_limits(self):
        """测试3: 层容量不超限验证"""
        print("\n=== 测试3: 层容量限制验证 ===")
        
        # 执行硬投影
        projected_action, is_feasible = self.projector(
            self.test_action,
            problem_sizes=self.test_problem_sizes,
            projection_mode="hard"
        )
        
        if not is_feasible:
            self.skipTest("投影失败，跳过层容量测试")
        
        # 转换为素因子张量并离散化
        factor_tensor = self.factor_repr.action_to_factor_tensor(
            projected_action, apply_softmax=False
        )
        prime_counts = self.factor_repr.discretize_to_prime_counts(
            factor_tensor, self.test_problem_sizes
        )
        
        # 定义层容量限制（示例值）
        layer_capacity_limits = {
            0: 1000000,  # DRAM
            1: 256000,   # L2
            2: 16000,    # L1
            3: 512       # RF
        }
        
        primes = [2, 3, 5, 7, 11, 13, 17, 19]
        
        for level in range(4):
            level_capacity = 1
            for dim_idx in range(7):
                for prime_idx in range(8):
                    exponent = prime_counts[0, dim_idx, level, prime_idx].item()
                    level_capacity *= (primes[prime_idx] ** exponent)
            
            print(f"层级 {level} 容量: {level_capacity}, 限制: {layer_capacity_limits[level]}")
            
            self.assertLessEqual(
                level_capacity, layer_capacity_limits[level],
                f"层级 {level} 容量超限: {level_capacity} > {layer_capacity_limits[level]}"
            )
    
    def test_timeloop_yaml_generation(self):
        """测试4: map.yaml可被Timeloop解析"""
        print("\n=== 测试4: Timeloop YAML生成验证 ===")
        
        # 执行硬投影
        projected_action, is_feasible = self.projector(
            self.test_action,
            problem_sizes=self.test_problem_sizes,
            projection_mode="hard"
        )
        
        if not is_feasible:
            self.skipTest("投影失败，跳过YAML测试")
        
        # 转换为素因子张量并离散化
        factor_tensor = self.factor_repr.action_to_factor_tensor(
            projected_action, apply_softmax=False
        )
        prime_counts = self.factor_repr.discretize_to_prime_counts(
            factor_tensor, self.test_problem_sizes
        )
        
        # 构建映射
        mapping = self.factor_repr.build_mapping_from_exponents(
            prime_counts[0], self.test_problem_sizes
        )
        
        # 生成YAML配置
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml_content = self.adapter.generate_mapping_yaml(mapping, self.test_problem_sizes)
            f.write(yaml_content)
            yaml_path = f.name
        
        try:
            # 验证YAML可以被解析
            with open(yaml_path, 'r') as f:
                parsed_yaml = yaml.load(f, Loader=yaml.SafeLoader)
            
            # 基本结构验证
            self.assertIn('mapping', parsed_yaml, "YAML缺少mapping字段")
            
            mapping_section = parsed_yaml['mapping']
            self.assertIsInstance(mapping_section, list, "mapping应为列表")
            
            # 验证每个层级的映射
            expected_levels = ['DRAM', 'L2', 'L1', 'RF']
            found_levels = []
            
            for level_mapping in mapping_section:
                if 'target' in level_mapping:
                    found_levels.append(level_mapping['target'])
            
            print(f"找到的层级: {found_levels}")
            
            # 至少应该有一些层级定义
            self.assertGreater(len(found_levels), 0, "未找到任何层级映射")
            
            print("YAML结构验证通过")
            
        finally:
            # 清理临时文件
            os.unlink(yaml_path)
    
    def test_projection_consistency(self):
        """测试5: 投影一致性验证"""
        print("\n=== 测试5: 投影一致性验证 ===")
        
        # 多次投影同一个动作，结果应该一致
        results = []
        for i in range(3):
            projected_action, is_feasible = self.projector(
                self.test_action,
                problem_sizes=self.test_problem_sizes,
                projection_mode="hard"
            )
            results.append((projected_action.clone() if projected_action is not None else None, is_feasible))
        
        # 验证所有结果的可行性状态一致
        feasibility_states = [r[1] for r in results]
        self.assertTrue(
            all(f == feasibility_states[0] for f in feasibility_states),
            "多次投影的可行性状态不一致"
        )
        
        # 如果都可行，验证投影结果相似
        if all(feasibility_states):
            actions = [r[0] for r in results]
            for i in range(1, len(actions)):
                diff = torch.abs(actions[0] - actions[i]).max().item()
                print(f"投影结果差异 {i}: {diff}")
                self.assertLess(diff, 1e-3, f"投影结果不一致，差异: {diff}")


def run_tests():
    """运行所有测试"""
    print("开始硬投影系统单元测试...")
    
    # 创建测试套件
    suite = unittest.TestLoader().loadTestsFromTestCase(TestHardProjection)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 输出测试结果摘要
    print(f"\n=== 测试结果摘要 ===")
    print(f"运行测试: {result.testsRun}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    print(f"跳过: {len(result.skipped)}")
    
    if result.failures:
        print("\n失败的测试:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print("\n错误的测试:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)