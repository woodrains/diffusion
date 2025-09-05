#!/usr/bin/env python3

import torch
from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector

def debug_projection_process():
    """详细调试投影过程"""
    print("=== 详细调试投影过程 ===")
    
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 生成测试动作
    action = torch.randn(336, device='cuda')
    problem_sizes = {'C': 16}
    
    print(f"原始动作范围: [{action.min().item():.3f}, {action.max().item():.3f}]")
    
    # 步骤1：转换为因子张量
    print("\n步骤1：转换为因子张量")
    factor_result = factor_repr.action_to_factor_tensor(action, problem_sizes)
    factor_tensor = factor_result['factor_tensor']
    order_config = factor_result['order_config']
    parallel_config = factor_result['parallel_config']
    
    # 步骤2：离散化为素因子计数
    print("\n步骤2：离散化为素因子计数")
    prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
    
    # 计算原始C维度乘积
    original_product = 1
    for level_name in prime_counts.keys():
        level_product = 1
        if 'C' in prime_counts[level_name]:
            for prime, count in prime_counts[level_name]['C'].items():
                if count > 0:
                    level_product *= (prime ** count)
        original_product *= level_product
    
    print(f"原始C维度乘积: {original_product}")
    
    # 步骤3：修复约束
    print("\n步骤3：修复约束")
    repaired_counts = projector._repair_constraints_dict(prime_counts, problem_sizes)
    
    # 计算修复后C维度乘积
    repaired_product = 1
    for level_name in repaired_counts.keys():
        level_product = 1
        if 'C' in repaired_counts[level_name]:
            for prime, count in repaired_counts[level_name]['C'].items():
                if count > 0:
                    level_product *= (prime ** count)
        repaired_product *= level_product
    
    print(f"修复后C维度乘积: {repaired_product}")
    
    # 步骤4：转换回因子张量
    print("\n步骤4：转换回因子张量")
    repaired_factor_tensor = projector._prime_counts_to_factor_tensor(repaired_counts)
    
    # 步骤5：验证修复后的因子张量
    print("\n步骤5：验证修复后的因子张量")
    verification_counts = factor_repr.discretize_to_prime_counts(
        repaired_factor_tensor, problem_sizes
    )
    
    # 计算验证时的C维度乘积
    verification_product = 1
    for level_name in verification_counts.keys():
        level_product = 1
        if 'C' in verification_counts[level_name]:
            for prime, count in verification_counts[level_name]['C'].items():
                if count > 0:
                    level_product *= (prime ** count)
        verification_product *= level_product
    
    print(f"验证时C维度乘积: {verification_product}")
    
    # 比较修复后和验证时的素因子分配
    print("\n修复后 vs 验证时的C维度分配:")
    level_names = ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer']
    for level_name in level_names:
        repaired_c = repaired_counts[level_name]['C']
        verification_c = verification_counts[level_name]['C']
        
        repaired_prod = 1
        for prime, count in repaired_c.items():
            if count > 0:
                repaired_prod *= (prime ** count)
        
        verification_prod = 1
        for prime, count in verification_c.items():
            if count > 0:
                verification_prod *= (prime ** count)
        
        match = "✓" if repaired_c == verification_c else "✗"
        print(f"{level_name}: 修复后={repaired_prod}, 验证时={verification_prod} {match}")
        
        if repaired_c != verification_c:
            print(f"  修复后: {repaired_c}")
            print(f"  验证时: {verification_c}")
    
    # 检查因子张量的logits
    print("\n修复后因子张量的C维度logits:")
    for i, level_name in enumerate(level_names):
        logits = repaired_factor_tensor[2, i, :]  # C维度是索引2
        max_logit = torch.max(logits).item()
        print(f"{level_name}: max_logit={max_logit:.1f}")
    
    # 验证结果
    verification_feasible = projector._validate_constraints_dict(
        verification_counts, problem_sizes
    )
    
    print(f"\n验证结果: {verification_feasible}")
    print(f"目标C维度: {problem_sizes['C']}")
    print(f"修复后乘积: {repaired_product}")
    print(f"验证时乘积: {verification_product}")
    
    if repaired_product != verification_product:
        print("\n⚠️  发现问题：修复后和验证时的乘积不一致！")
    else:
        print("\n✓ 修复后和验证时的乘积一致")

if __name__ == "__main__":
    debug_projection_process()