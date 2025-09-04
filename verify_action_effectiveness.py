#!/usr/bin/env python3
"""
验证动作有效性：测试修复后的算法是否真正让动作影响mapping生成
"""

import os
import sys
import torch
import numpy as np
import hashlib
import yaml
from collections import defaultdict

sys.path.append('/root/GRL-tensortuing/experiment930')

from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment

def compute_mapping_hash(mapping_path: str) -> str:
    """计算mapping文件的哈希值"""
    try:
        with open(mapping_path, 'r') as f:
            content = f.read()
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    except:
        return "ERROR"

def test_action_effectiveness():
    """测试动作是否真正影响mapping生成"""
    print("🔬 验证动作有效性测试")
    print("=" * 60)
    
    # 设置
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml"
    problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/problem.yaml"
    
    # 创建trainer和环境
    trainer = EnhancedQGPOTrainer(device=device)
    
    # 测试1：多次采样，观察mapping哈希是否变化
    print("\n📋 测试1：多次策略采样的mapping差异性")
    print("-" * 40)
    
    mapping_hashes = []
    rewards = []
    
    for i in range(5):
        # 重置环境
        state = trainer.env.reset(arch_path, problem_path)
        
        # 策略采样
        trainer.policy.eval()
        with torch.no_grad():
            policy_output = trainer.policy(
                state.unsqueeze(0), 
                training=False,
                cfg_guidance=i % 2 == 0  # 交替使用CFG
            )
            action = policy_output['action'].squeeze(0)
        
        print(f"  采样{i+1}: action前5维={action[:5].cpu().numpy()}")
        
        # 环境步进（使用外部动作）
        next_state, reward, done, info = trainer.env.step(state, external_output=policy_output)
        
        # 获取mapping哈希
        mapping_path = info['mapping_path']
        mapping_hash = compute_mapping_hash(mapping_path)
        
        mapping_hashes.append(mapping_hash)
        rewards.append(reward)
        
        print(f"    → mapping哈希: {mapping_hash}, 奖励: {reward:.4f}, 有效: {info['is_valid']}")
    
    # 分析差异性
    unique_hashes = len(set(mapping_hashes))
    unique_rewards = len(set(rewards))
    
    print(f"\n📊 差异性分析:")
    print(f"  独特mapping数量: {unique_hashes}/5")
    print(f"  独特奖励数量: {unique_rewards}/5") 
    
    if unique_hashes >= 3:
        print("  ✅ 动作成功影响mapping生成，多样性良好")
    elif unique_hashes >= 2:
        print("  ⚠️  动作部分影响mapping，多样性一般")
    else:
        print("  ❌ 动作未影响mapping，所有mapping相同")
    
    # 测试2：对比修复前后的行为
    print("\n📋 测试2：缓存命中率分析")
    print("-" * 40)
    
    # 清空缓存并重新测试
    cache_file = "/tmp/solution_b_timeloop_cache.json"
    if os.path.exists(cache_file):
        os.remove(cache_file)
        print("  已清空缓存文件")
    
    cache_hits = 0
    cache_misses = 0
    
    for i in range(3):
        state = trainer.env.reset(arch_path, problem_path)
        
        with torch.no_grad():
            policy_output = trainer.policy(state.unsqueeze(0), training=False)
        
        print(f"  测试{i+1}:")
        next_state, reward, done, info = trainer.env.step(state, external_output=policy_output)
        
        # 简单统计：如果奖励相同且mapping哈希相同，可能是缓存命中
        mapping_hash = compute_mapping_hash(info['mapping_path'])
        print(f"    mapping哈希: {mapping_hash}, 奖励: {reward:.4f}")
        
        if i > 0 and mapping_hash in mapping_hashes[:i]:
            cache_hits += 1
            print("    → 可能的缓存命中")
        else:
            cache_misses += 1
            print("    → 可能的缓存缺失")
    
    print(f"\n  缓存统计: 命中={cache_hits}, 缺失={cache_misses}")
    
    # 测试3：验证奖励不再全部为0
    print("\n📋 测试3：奖励分布验证")
    print("-" * 40)
    
    non_zero_rewards = [r for r in rewards if abs(r) > 0.001]
    print(f"  非零奖励数量: {len(non_zero_rewards)}/5")
    print(f"  奖励范围: [{min(rewards):.4f}, {max(rewards):.4f}]")
    print(f"  奖励标准差: {np.std(rewards):.4f}")
    
    if len(non_zero_rewards) >= 4:
        print("  ✅ 奖励归一化修复成功，不再全部为0")
    elif len(non_zero_rewards) >= 2:
        print("  ⚠️  奖励部分恢复，仍需观察")
    else:
        print("  ❌ 奖励仍然被压零，需进一步调试")
    
    print("\n🎯 总结")
    print("=" * 60)
    print(f"✅ 修复验证完成!")
    print(f"   - 动作→mapping多样性: {unique_hashes}/5")
    print(f"   - 奖励非零比例: {len(non_zero_rewards)}/5") 
    print(f"   - 缓存命中/缺失: {cache_hits}/{cache_misses}")
    
    if unique_hashes >= 3 and len(non_zero_rewards) >= 3:
        print("🎉 核心修复目标达成：动作生效 + 奖励恢复")
        return True
    else:
        print("⚠️  仍需进一步调试")
        return False

if __name__ == "__main__":
    success = test_action_effectiveness()
    exit(0 if success else 1)
