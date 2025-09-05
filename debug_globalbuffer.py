#!/usr/bin/env python3

import torch
from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector

def debug_globalbuffer_issue():
    """调试GlobalBuffer层级的问题"""
    print("=== 调试GlobalBuffer问题 ===")
    
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 生成测试动作
    action = torch.randn(336, device='cuda')
    problem_sizes = {'C': 16}
    
    # 转换为因子张量
    factor_result = factor_repr.action_to_factor_tensor(action, problem_sizes)
    factor_tensor = factor_result['factor_tensor']
    
    # 离散化为素因子计数
    prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
    
    # 修复约束
    repaired_counts = projector._repair_constraints_dict(prime_counts, problem_sizes)
    
    # 转换回因子张量
    repaired_factor = projector._prime_counts_to_factor_tensor(repaired_counts)
    
    print("修复后的素因子分配（C维度）:")
    for level_name in repaired_counts.keys():
        if 'C' in repaired_counts[level_name]:
            level_counts = repaired_counts[level_name]['C']
            level_product = 1
            for prime, count in level_counts.items():
                if count > 0:
                    level_product *= (prime ** count)
            print(f"{level_name}: {level_counts} -> 乘积={level_product}")
    
    print("\n修复后因子张量的C维度logits:")
    level_names = ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer']
    for i, level_name in enumerate(level_names):
        logits = repaired_factor[2, i, :]  # C维度是索引2
        max_logit = torch.max(logits).item()
        print(f"{level_name} (层级{i}): {logits}")
        print(f"  最高logit: {max_logit:.3f}")
        print(f"  是否大于0: {max_logit > 0.0}")
    
    # 重新离散化
    print("\n重新离散化结果:")
    final_counts = factor_repr.discretize_to_prime_counts(repaired_factor, problem_sizes)
    
    for level_name in final_counts.keys():
        if 'C' in final_counts[level_name]:
            level_counts = final_counts[level_name]['C']
            level_product = 1
            for prime, count in level_counts.items():
                if count > 0:
                    level_product *= (prime ** count)
            print(f"{level_name}: {level_counts} -> 乘积={level_product}")
    
    # 计算总乘积
    total_product = 1
    for level_name in final_counts.keys():
        level_product = 1
        if 'C' in final_counts[level_name]:
            for prime, count in final_counts[level_name]['C'].items():
                if count > 0:
                    level_product *= (prime ** count)
        total_product *= level_product
    
    print(f"\n最终总乘积: {total_product}")
    print(f"目标: {problem_sizes['C']}")
    print(f"匹配: {'✓' if total_product == problem_sizes['C'] else '✗'}")

if __name__ == "__main__":
    debug_globalbuffer_issue()