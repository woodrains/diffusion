#!/usr/bin/env python3

import torch
from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector

def debug_prime_counts():
    """调试素因子计数的修复过程"""
    print("=== 调试素因子计数修复 ===")
    
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 生成测试动作
    action = torch.randn(336, device='cuda')
    problem_sizes = {'C': 16}
    
    # 转换为因子张量
    factor_result = factor_repr.action_to_factor_tensor(action, problem_sizes)
    factor_tensor = factor_result['factor_tensor']
    order_config = factor_result['order_config']
    parallel_config = factor_result['parallel_config']
    
    # 离散化
    prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
    
    print("原始素因子计数:")
    for level_name in ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer']:
        if level_name in prime_counts and 'C' in prime_counts[level_name]:
            counts = prime_counts[level_name]['C']
            product = 1
            for prime, count in counts.items():
                if count > 0:
                    product *= (prime ** count)
            print(f"{level_name}: {counts} -> 乘积={product}")
    
    # 修复约束
    fixed_prime_counts = projector._repair_constraints_dict(prime_counts, problem_sizes)
    
    print("\n修复后素因子计数:")
    for level_name in ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer']:
        if level_name in fixed_prime_counts and 'C' in fixed_prime_counts[level_name]:
            counts = fixed_prime_counts[level_name]['C']
            product = 1
            for prime, count in counts.items():
                if count > 0:
                    product *= (prime ** count)
            print(f"{level_name}: {counts} -> 乘积={product}")
        else:
            print(f"{level_name}: 无分配")
    
    # 计算总乘积
    total_product = 1
    for level_name in ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer']:
        if level_name in fixed_prime_counts and 'C' in fixed_prime_counts[level_name]:
            level_product = 1
            for prime, count in fixed_prime_counts[level_name]['C'].items():
                if count > 0:
                    level_product *= (prime ** count)
            total_product *= level_product
    
    print(f"\n修复后总乘积: {total_product}")
    print(f"目标: {problem_sizes['C']}")
    print(f"匹配: {'✓' if total_product == problem_sizes['C'] else '✗'}")

if __name__ == "__main__":
    debug_prime_counts()