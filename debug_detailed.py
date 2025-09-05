import torch
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from utils.factor_tensor_representation import FactorTensorRepresentation
from utils.feasibility_projector import FeasibilityProjector

# 初始化
device = "cuda:0" if torch.cuda.is_available() else "cpu"
factor_repr = FactorTensorRepresentation(device=device)
projector = FeasibilityProjector(factor_repr)

# 问题大小
problem_sizes = {'N': 1, 'K': 32, 'C': 16, 'P': 28, 'Q': 28, 'R': 3, 'S': 3}

print("=== 详细调试 ===")

# 手动创建修复后的素因子计数（C=16=2^4）
repaired_counts = {
    'PsumRegFile': {'C': {2: 1, 3: 0, 5: 0, 7: 0, 11: 0, 13: 0, 17: 0, 19: 0}},
    'WeightRegFile': {'C': {2: 1, 3: 0, 5: 0, 7: 0, 11: 0, 13: 0, 17: 0, 19: 0}},
    'InputRegFile': {'C': {2: 1, 3: 0, 5: 0, 7: 0, 11: 0, 13: 0, 17: 0, 19: 0}},
    'DummyBuffer': {'C': {2: 1, 3: 0, 5: 0, 7: 0, 11: 0, 13: 0, 17: 0, 19: 0}},
    'GlobalBuffer': {'C': {2: 0, 3: 0, 5: 0, 7: 0, 11: 0, 13: 0, 17: 0, 19: 0}}
}

# 验证修复后的乘积
print("修复后的素因子分配（C维度）:")
total_product = 1
for level_name, level_data in repaired_counts.items():
    if 'C' in level_data:
        level_product = 1
        for prime, count in level_data['C'].items():
            if count > 0:
                level_product *= (prime ** count)
                total_product *= (prime ** count)
        print(f"{level_name}: {level_data['C']} -> 乘积={level_product}")
print(f"总乘积: {total_product}")

# 转换为因子张量
print("\n--- 转换为因子张量 ---")
repaired_factor_tensor = projector._prime_counts_to_factor_tensor(repaired_counts)
print(f"因子张量形状: {repaired_factor_tensor.shape}")

# 检查C维度的logits
print("\nC维度各层级的logits:")
for level_idx, level_name in enumerate(factor_repr.storage_levels):
    c_logits = repaired_factor_tensor[2, level_idx, :]  # C是索引2
    print(f"{level_name} (层级{level_idx}): {c_logits}")
    max_idx = torch.argmax(c_logits).item()
    max_prime = factor_repr.prime_factors[max_idx]
    print(f"  最高logit素数: {max_prime}")

# 重新离散化
print("\n--- 重新离散化 ---")
rediscretized_counts = factor_repr.discretize_to_prime_counts(repaired_factor_tensor, problem_sizes)

print("重新离散化后的C维度:")
final_product = 1
for level_name in factor_repr.storage_levels:
    if 'C' in rediscretized_counts[level_name]:
        level_product = 1
        for prime, count in rediscretized_counts[level_name]['C'].items():
            if count > 0:
                level_product *= (prime ** count)
                final_product *= (prime ** count)
        print(f"{level_name}: {rediscretized_counts[level_name]['C']} -> 乘积={level_product}")
print(f"最终乘积: {final_product}")