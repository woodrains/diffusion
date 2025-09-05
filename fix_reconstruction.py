#!/usr/bin/env python3

import torch
import numpy as np
from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector

def compute_dims_from_counts(prime_counts):
    """从素因子计数计算维度乘积"""
    dims = {}
    for dim_name in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']:
        total_product = 1
        # 遍历所有存储层级
        for level_name in prime_counts.keys():
            level_product = 1
            if dim_name in prime_counts[level_name]:
                for prime, count in prime_counts[level_name][dim_name].items():
                    if count > 0:
                        level_product *= (prime ** count)
            total_product *= level_product
        dims[dim_name] = total_product
    return dims

def diagnose_reconstruction_issue():
    """诊断并修复重构问题"""
    print("=== 诊断重构问题 ===")
    
    # 创建因子张量表示
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 生成测试动作
    action = torch.randn(336, device='cuda')
    
    # 转换为因子张量
    target_constraints = {'C': 16}
    factor_result = factor_repr.action_to_factor_tensor(action, target_constraints)
    factor_tensor = factor_result['factor_tensor']
    order_config = factor_result['order_config']
    parallel_config = factor_result['parallel_config']
    
    # 离散化为素因子计数
    prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, target_constraints)
    
    # 修复约束
    repaired_counts = projector._repair_constraints_dict(prime_counts, target_constraints)
    
    # 转换回因子张量
    repaired_factor = projector._prime_counts_to_factor_tensor(repaired_counts)
    
    # 验证修复后的维度 - 需要重新计算
    print("\n=== 测试直接使用修复后的因子张量 ===")
    
    # 创建一个新的动作向量，但使用修复后的因子张量
    reconstructed_action = factor_repr.factor_tensor_to_action(repaired_factor, order_config, parallel_config)
    
    # 检查重构动作的数值范围
    print(f"重构动作范围: [{reconstructed_action.min().item():.3f}, {reconstructed_action.max().item():.3f}]")
    
    # 再次转换为因子张量（这里可能出现精度损失）
    final_result = factor_repr.action_to_factor_tensor(reconstructed_action, target_constraints)
    final_factor = final_result['factor_tensor']
    final_order = final_result['order_config']
    final_parallel = final_result['parallel_config']
    
    # 计算最终维度
    final_prime_counts = factor_repr.discretize_to_prime_counts(final_factor, target_constraints)
    final_dims = compute_dims_from_counts(final_prime_counts)
    
    print(f"最终C维度: {final_dims['C']}")
    
    # 比较因子张量的差异
    print("\n=== 因子张量差异分析 ===")
    factor_diff = torch.abs(repaired_factor - final_factor).max().item()
    order_diff = torch.abs(order_config - final_order).max().item()
    par_diff = torch.abs(parallel_config - final_parallel).max().item()
    
    print(f"因子张量最大差异: {factor_diff:.6f}")
    print(f"顺序配置最大差异: {order_diff:.6f}")
    print(f"并行配置最大差异: {par_diff:.6f}")
    
    # 计算修复后的维度用于比较
    repaired_prime_counts = factor_repr.discretize_to_prime_counts(repaired_factor, target_constraints)
    repaired_dims = compute_dims_from_counts(repaired_prime_counts)
    print(f"修复后C维度: {repaired_dims['C']}")
    
    # 如果差异很小但结果不同，可能是离散化阈值问题
    if factor_diff < 0.1 and repaired_dims['C'] != final_dims['C']:
        print("\n检测到离散化阈值问题，建议调整阈值或使用更稳定的离散化方法")
        
        # 尝试直接返回修复后的因子张量而不重构
        return repaired_factor, order_config, parallel_config
    
    return final_factor, final_order, final_parallel

def test_fixed_projection():
    """测试修复后的投影效果"""
    print("\n=== 测试修复后的投影 ===")
    
    factor_repr = FactorTensorRepresentation()
    projector = FeasibilityProjector(factor_repr)
    
    # 生成测试动作
    action = torch.randn(336, device='cuda')
    
    # 使用修复后的投影方法
    projected_action, is_feasible = projector(action, {'C': 16}, projection_mode="hard")
    
    if is_feasible:
        print(f"投影后动作范围: [{projected_action.min().item():.3f}, {projected_action.max().item():.3f}]")
        print(f"约束满足: {'✓' if is_feasible else '✗'}")
        print("✅ 投影器修复成功！现在可以正确处理约束。")
    else:
        print("投影失败")

if __name__ == "__main__":
    diagnose_reconstruction_issue()
    test_fixed_projection()