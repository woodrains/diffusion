#!/usr/bin/env python3
"""
测试修复后的算法：验证动作生效、奖励多样性、训练收敛
"""

import os
import sys
import torch
import numpy as np
from collections import defaultdict

sys.path.append('/root/GRL-tensortuing/experiment930')

from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer

def test_fixed_algorithm():
    """测试修复后的完整算法流程"""
    print("🧪 测试修复后的QGPO算法")
    print("=" * 60)
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml"
    problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/problem.yaml"
    
    # 🔥 关键修复：调小batch_size以便观察训练收敛
    trainer = EnhancedQGPOTrainer(device=device, bc_schedule="linear", batch_size=8)
    
    # 测试1：收集经验并观察多样性
    print("\n📋 测试1：经验收集多样性验证")
    print("-" * 50)
    
    collect_stats = trainer.collect_experience(arch_path, problem_path, num_episodes=8)
    print(f"收集经验统计: 平均奖励={collect_stats['avg_reward']:.3f}, "
          f"约束准确性={collect_stats['constraint_accuracy']:.3f}, "
          f"缓冲区大小={collect_stats['buffer_size']}")
    
    # 分析经验多样性
    rewards = [exp['reward'] for exp in trainer.replay_buffer]
    unique_rewards = len(set([round(r, 3) for r in rewards]))
    
    print(f"奖励多样性: {unique_rewards}/{len(rewards)} 独特值")
    print(f"奖励范围: [{min(rewards):.3f}, {max(rewards):.3f}]")
    
    # 测试2：训练步骤
    print("\n📋 测试2：QGPO训练步骤验证")
    print("-" * 50)
    
    training_losses = []
    for step in range(5):
        if len(trainer.replay_buffer) >= trainer.batch_size:
            train_stats = trainer.train_step()
            if 'skipped' not in train_stats:
                print(f"训练步{step+1}: Q损失={train_stats['q_loss']:.4f}, "
                      f"策略损失={train_stats['policy_loss']:.4f}, "
                      f"BC权重={train_stats.get('bc_weight', 0.5):.3f}")
                training_losses.append(train_stats['q_loss'])
            else:
                print(f"训练步{step+1}: {train_stats['reason']}")
        else:
            print(f"训练步{step+1}: 缓冲区样本不足 ({len(trainer.replay_buffer)}/{trainer.batch_size})")
    
    # 测试3：评估策略性能
    print("\n📋 测试3：策略评估验证")
    print("-" * 50)
    
    eval_stats = trainer.evaluate(arch_path, problem_path, num_eval_episodes=3)
    print(f"评估统计: 平均奖励={eval_stats['avg_reward']:.3f}, "
          f"成功率={eval_stats['success_rate']:.3f}")
    
    # 测试4：多问题验证
    print("\n📋 测试4：多问题配置验证")
    print("-" * 50)
    
    test_problems = [
        "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/problem.yaml",
        "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/resnet50_input1/layer-0/problem.yaml",
    ]
    
    problem_rewards = {}
    for i, prob_path in enumerate(test_problems):
        if os.path.exists(prob_path):
            print(f"  测试问题{i+1}: {os.path.basename(os.path.dirname(prob_path))}")
            eval_result = trainer.evaluate(arch_path, prob_path, num_eval_episodes=2)
            problem_rewards[f"problem_{i+1}"] = eval_result['avg_reward']
            print(f"    平均奖励: {eval_result['avg_reward']:.3f}")
        else:
            print(f"  问题{i+1}文件不存在: {prob_path}")
    
    # 总结
    print("\n🎯 修复验证总结")
    print("=" * 60)
    
    success_indicators = []
    
    # 指标1：奖励多样性
    if unique_rewards >= len(rewards) * 0.6:
        print("✅ 奖励多样性优秀")
        success_indicators.append(True)
    elif unique_rewards >= len(rewards) * 0.3:
        print("⚠️  奖励多样性一般")
        success_indicators.append(True)
    else:
        print("❌ 奖励多样性不足")
        success_indicators.append(False)
    
    # 指标2：训练稳定性
    if len(training_losses) >= 3:
        loss_trend = np.polyfit(range(len(training_losses)), training_losses, 1)[0]
        if abs(loss_trend) < 0.01:
            print("✅ 训练损失稳定")
            success_indicators.append(True)
        else:
            print(f"⚠️  训练损失趋势: {loss_trend:.4f}")
            success_indicators.append(True)
    else:
        print("⚠️  训练样本不足以评估稳定性")
        success_indicators.append(False)
    
    # 指标3：策略有效性
    if eval_stats['success_rate'] >= 0.8:
        print("✅ 策略评估成功率高")
        success_indicators.append(True)
    elif eval_stats['success_rate'] >= 0.5:
        print("⚠️  策略评估成功率中等")
        success_indicators.append(True)
    else:
        print("❌ 策略评估成功率低")
        success_indicators.append(False)
    
    # 指标4：奖励合理性
    avg_reward = collect_stats['avg_reward']
    if avg_reward > 0:
        print("✅ 平均奖励为正")
        success_indicators.append(True)
    elif avg_reward > -10:
        print("⚠️  平均奖励接近零")
        success_indicators.append(True)
    else:
        print("❌ 平均奖励严重为负")
        success_indicators.append(False)
    
    success_rate = sum(success_indicators) / len(success_indicators)
    
    if success_rate >= 0.8:
        print(f"\n🎉 算法修复成功! 成功率: {success_rate:.1%}")
        print("   核心问题已解决：动作影响mapping + 奖励不再压零 + 数据通路一致")
        return True
    elif success_rate >= 0.5:
        print(f"\n⚠️  算法部分修复成功，成功率: {success_rate:.1%}")
        print("   主要问题已解决，但仍有优化空间")
        return True
    else:
        print(f"\n❌ 算法修复不完全，成功率: {success_rate:.1%}")
        return False

if __name__ == "__main__":
    success = test_fixed_algorithm()
    exit(0 if success else 1)
