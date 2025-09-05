#!/usr/bin/env python3

import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from utils.factor_tensor_representation import FactorTensorRepresentation, FeasibilityProjector
import torch

def test_constraint_understanding():
    print("🔍 测试约束理解...")
    
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 手动创建一个满足约束的素因子分配
    problem_sizes = {'K': 8, 'C': 4, 'P': 4, 'Q': 4, 'N': 1, 'R': 1, 'S': 1}
    
    # 初始化空的素因子计数
    prime_counts = {}
    for level_name in factor_repr.storage_levels:
        prime_counts[level_name] = {}
        for dim_name in factor_repr.problem_dims:
            prime_counts[level_name][dim_name] = {}
            for prime in factor_repr.prime_factors:
                prime_counts[level_name][dim_name][prime] = 0
    
    print("\n📊 手动分配素因子:")
    # K = 8 = 2^3，分配到3个不同层级
    prime_counts['PsumRegFile']['K'][2] = 1  # 2^1 = 2
    prime_counts['WeightRegFile']['K'][2] = 1  # 2^1 = 2  
    prime_counts['InputRegFile']['K'][2] = 1  # 2^1 = 2
    # 总乘积: 2 * 2 * 2 = 8 ✓
    
    # C = 4 = 2^2，分配到2个层级
    prime_counts['DummyBuffer']['C'][2] = 1  # 2^1 = 2
    prime_counts['GlobalBuffer']['C'][2] = 1  # 2^1 = 2
    # 总乘积: 2 * 2 = 4 ✓
    
    # P = 4 = 2^2，分配到2个层级
    prime_counts['PsumRegFile']['P'][2] = 1  # 2^1 = 2
    prime_counts['WeightRegFile']['P'][2] = 1  # 2^1 = 2
    # 总乘积: 2 * 2 = 4 ✓
    
    # Q = 4 = 2^2，分配到2个层级
    prime_counts['InputRegFile']['Q'][2] = 1  # 2^1 = 2
    prime_counts['DummyBuffer']['Q'][2] = 1  # 2^1 = 2
    # 总乘积: 2 * 2 = 4 ✓
    
    print("\n🎯 验证手动分配:")
    for dim_name in ['K', 'C', 'P', 'Q']:
        print(f"\n{dim_name} (目标={problem_sizes[dim_name]}):")
        total_product = 1
        level_products = []
        
        for level_name in factor_repr.storage_levels:
            level_product = 1
            level_factors = []
            for prime, exp in prime_counts[level_name][dim_name].items():
                if exp > 0:
                    level_product *= (prime ** exp)
                    level_factors.append(f"{prime}^{exp}")
            
            if level_product > 1:  # 只显示有分配的层级
                level_products.append(f"{level_name}={level_product}")
                print(f"  {level_name}: {' * '.join(level_factors)} = {level_product}")
            
            total_product *= level_product
        
        print(f"  总乘积: {' * '.join([str(p.split('=')[1]) for p in level_products])} = {total_product}")
        
        if total_product == problem_sizes[dim_name]:
            print(f"  ✅ 约束满足")
        else:
            print(f"  ❌ 约束违反")
    
    print("\n📊 转换为因子张量并测试离散化:")
    factor_tensor = projector._prime_counts_to_tensor(prime_counts)
    
    # 测试离散化
    discretized_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
    
    print("\n🎯 离散化后验证:")
    for dim_name in ['K', 'C', 'P', 'Q']:
        print(f"\n{dim_name} (目标={problem_sizes[dim_name]}):")
        total_product = 1
        
        for level_name in factor_repr.storage_levels:
            level_product = 1
            level_factors = []
            for prime, exp in discretized_counts[level_name][dim_name].items():
                if exp > 0:
                    level_product *= (prime ** exp)
                    level_factors.append(f"{prime}^{exp}")
            
            if level_product > 1:
                print(f"  {level_name}: {' * '.join(level_factors)} = {level_product}")
            
            total_product *= level_product
        
        print(f"  总乘积: {total_product}")
        
        if total_product == problem_sizes[dim_name]:
            print(f"  ✅ 约束满足")
        else:
            print(f"  ❌ 约束违反")

if __name__ == "__main__":
    test_constraint_understanding()