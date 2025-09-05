#!/usr/bin/env python3

import torch
import numpy as np
from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector

# 初始化
device = "cuda:0" if torch.cuda.is_available() else "cpu"
factor_repr = FactorTensorRepresentation(device=device)
projector = FeasibilityProjector(factor_repr)

# 问题规模
problem_sizes = {'R': 3, 'S': 3, 'P': 28, 'Q': 28, 'N': 1, 'K': 32, 'C': 16}

# 生成随机动作
torch.manual_seed(42)
action = torch.randn(336, device=device) * 2

print("=== 调试投影流程 ===")
print(f"原始动作范围: [{action.min():.3f}, {action.max():.3f}]")

# 步骤1：动作转换为因子张量
factor_result = factor_repr.action_to_factor_tensor(action, problem_sizes)
factor_tensor = factor_result['factor_tensor']
order_config = factor_result['order_config']
parallel_config = factor_result['parallel_config']

print(f"因子张量形状: {factor_tensor.shape}")
print(f"顺序配置形状: {order_config.shape}")
print(f"并行配置形状: {parallel_config.shape}")

# 步骤2：离散化为素因子计数
prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)

# 计算当前乘积
for dim_name in ['K', 'C']:
    current_product = 1
    for level_name in prime_counts.keys():
        if dim_name in prime_counts[level_name]:
            for prime, count in prime_counts[level_name][dim_name].items():
                if count > 0:
                    current_product *= (prime ** count)
    target_size = problem_sizes.get(dim_name, 1)
    print(f"维度 {dim_name}: 目标={target_size}, 当前乘积={current_product}")

# 步骤3：修复约束
print("\n--- 修复约束 ---")
repaired_counts = projector._repair_constraints_dict(prime_counts, problem_sizes)

# 验证修复后的乘积
for dim_name in ['K', 'C']:
    current_product = 1
    for level_name in repaired_counts.keys():
        if dim_name in repaired_counts[level_name]:
            for prime, count in repaired_counts[level_name][dim_name].items():
                if count > 0:
                    current_product *= (prime ** count)
    target_size = problem_sizes.get(dim_name, 1)
    print(f"修复后维度 {dim_name}: 目标={target_size}, 当前乘积={current_product}")

# 步骤4：转换回因子张量
print("\n--- 转换回因子张量 ---")
repaired_factor_tensor = projector._prime_counts_to_factor_tensor(repaired_counts)
print(f"修复后因子张量形状: {repaired_factor_tensor.shape}")

# 步骤5：重构动作
print("\n--- 重构动作 ---")
reconstructed_action = factor_repr.factor_tensor_to_action(
    repaired_factor_tensor, order_config, parallel_config
)
print(f"重构动作形状: {reconstructed_action.shape}")
print(f"重构动作范围: [{reconstructed_action.min():.3f}, {reconstructed_action.max():.3f}]")

# 步骤6：直接验证修复后的因子张量
print("\n--- 验证修复后的因子张量 ---")
for dim_name in ['K', 'C']:
    target_size = problem_sizes[dim_name]
    actual_product = 1
    for level_name in repaired_counts.keys():
        if dim_name in repaired_counts[level_name]:
            for prime, count in repaired_counts[level_name][dim_name].items():
                if count > 0:
                    actual_product *= (prime ** count)
    print(f"修复后维度 {dim_name}: 目标={target_size}, 实际={actual_product}")

# 步骤7：验证重构后的动作
print("\n--- 验证重构后的动作 ---")
final_factor_result = factor_repr.action_to_factor_tensor(reconstructed_action, problem_sizes)
final_factor_tensor = final_factor_result['factor_tensor']
final_prime_counts = factor_repr.discretize_to_prime_counts(final_factor_tensor, problem_sizes)

# 计算最终乘积
for dim_name in ['K', 'C']:
    current_product = 1
    for level_name in final_prime_counts.keys():
        if dim_name in final_prime_counts[level_name]:
            for prime, count in final_prime_counts[level_name][dim_name].items():
                if count > 0:
                    current_product *= (prime ** count)
    target_size = problem_sizes.get(dim_name, 1)
    print(f"最终维度 {dim_name}: 目标={target_size}, 实际={current_product}")

print("\n=== 调试完成 ===")