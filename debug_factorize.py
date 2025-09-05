#!/usr/bin/env python3

import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from utils.factor_tensor_representation import FactorTensorRepresentation, FeasibilityProjector
import torch

def test_factorization():
    print("🔍 测试素因子分解...")
    
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 测试_factorize_to_primes方法
    test_numbers = [8, 4, 16, 32, 64]
    
    for num in test_numbers:
        factors = projector._factorize_to_primes(num)
        print(f"\n{num} = {factors}")
        
        # 验证分解结果
        product = 1
        for prime, exp in factors.items():
            product *= (prime ** exp)
        print(f"验证: {product} == {num} ? {product == num}")
    
    # 测试问题大小分解
    problem_sizes = {'K': 8, 'C': 4, 'P': 4, 'Q': 4}
    print("\n🎯 问题大小分解:")
    for dim, size in problem_sizes.items():
        factors = projector._factorize_to_primes(size)
        print(f"{dim}={size}: {factors}")
    
    # 测试约束强制
    print("\n🔧 测试约束强制...")
    
    # 创建空的prime_counts结构
    prime_counts = {}
    for level_name in factor_repr.storage_levels:
        level_counts = {}
        for dim_name in factor_repr.problem_dims:
            dim_counts = {p: 0 for p in factor_repr.prime_factors}
            level_counts[dim_name] = dim_counts
        prime_counts[level_name] = level_counts
    
    print("初始prime_counts结构创建完成")
    
    # 应用乘积约束
    constrained_counts = projector._enforce_product_constraints(prime_counts, problem_sizes)
    
    print("\n约束后的分配:")
    for dim_name in ['K', 'C', 'P', 'Q']:
        print(f"\n{dim_name} (目标={problem_sizes[dim_name]}):")
        total_product = 1
        for level_name in factor_repr.storage_levels:
            level_product = 1
            level_factors = []
            for prime, exp in constrained_counts[level_name][dim_name].items():
                if exp > 0:
                    level_product *= (prime ** exp)
                    level_factors.append(f"{prime}^{exp}")
            if level_factors:
                print(f"  {level_name}: {' * '.join(level_factors)} = {level_product}")
            total_product *= level_product
        print(f"  总乘积: {total_product}")

if __name__ == "__main__":
    test_factorization()