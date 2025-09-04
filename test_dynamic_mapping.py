"""
测试动态mapping生成和QGPO策略更新
"""

import torch
import numpy as np
import os
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.solution_b_policy import create_solution_b_policy
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment
from train_solution_b_qgpo import SolutionBQGPOTrainer


def test_dynamic_mapping_generation():
    """
    测试动态mapping生成：验证不同策略输出产生不同的mapping配置
    """
    print("🔍 测试动态mapping生成...")
    
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    policy = create_solution_b_policy(device=device)
    adapter = SolutionBTimeloopAdapter(device=device)
    
    # 创建3个不同的状态输入
    states = [
        torch.randn(252, device=device),
        torch.randn(252, device=device) * 2,  # 不同的分布
        torch.randn(252, device=device) * 0.5  # 不同的尺度
    ]
    
    mapping_configs = []
    
    print("生成不同的mapping配置...")
    for i, state in enumerate(states):
        with torch.no_grad():
            # 阶段1：获取策略输出
            output = policy(state.unsqueeze(0), phase=1, training=False)
            action = output['action'].squeeze(0)  # (336,)
        
        # 转换为mapping配置
        mapping_path = adapter.convert_phase1_action_to_mapping(
            action,
            arch_path="/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss_4x.yaml",
            problem_path="/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml",
            output_dir=f"/tmp/dynamic_test_{i}"
        )
        
        # 读取生成的配置
        import yaml
        with open(mapping_path, 'r') as f:
            config = yaml.safe_load(f)
        
        mapping_configs.append(config)
        print(f"   配置{i+1}: {mapping_path}")
    
    # 比较配置差异
    print("\n📊 配置差异分析:")
    
    # 检查第一个temporal mapping的factors
    for i, config in enumerate(mapping_configs):
        if 'mapping' in config:
            for item in config['mapping']:
                if item.get('type') == 'temporal' and 'factors' in item:
                    print(f"   配置{i+1}的第一个temporal factors: {item['factors']}")
                    break
    
    # 验证配置确实不同
    configs_different = False
    if len(mapping_configs) >= 2:
        config1_str = str(mapping_configs[0])
        config2_str = str(mapping_configs[1])
        configs_different = config1_str != config2_str
    
    print(f"\n✅ 配置是否不同: {'是' if configs_different else '否'}")
    
    return configs_different


def test_qgpo_policy_updates():
    """
    测试QGPO策略更新：验证策略网络参数确实在变化
    """
    print("\n🚀 测试QGPO策略更新...")
    
    trainer = SolutionBQGPOTrainer()
    
    # 记录策略网络的初始参数
    initial_params = {}
    for name, param in trainer.policy.named_parameters():
        initial_params[name] = param.clone().detach()
    
    print(f"   初始策略参数示例: {list(initial_params.keys())[:3]}")
    
    # 创建一些模拟经验
    device = trainer.device
    for _ in range(20):
        experience = {
            'state': torch.randn(252),
            'action': torch.randn(336),
            'reward': np.random.uniform(-100, -10),  # 不同的奖励
            'next_state': torch.randn(252),
            'done': False,
            'phase': np.random.choice([1, 2])
        }
        trainer.replay_buffer.append(experience)
    
    print(f"   添加了 {len(trainer.replay_buffer)} 个经验到回放缓冲区")
    
    # 执行网络更新
    print("   执行QGPO网络更新...")
    trainer._update_networks()
    
    # 检查策略参数是否发生变化
    params_changed = False
    max_change = 0.0
    
    for name, param in trainer.policy.named_parameters():
        if name in initial_params:
            change = torch.abs(param - initial_params[name]).max().item()
            max_change = max(max_change, change)
            if change > 1e-6:
                params_changed = True
    
    print(f"   策略参数是否变化: {'是' if params_changed else '否'}")
    print(f"   最大参数变化: {max_change:.8f}")
    
    return params_changed


def test_reward_variation():
    """
    测试奖励变化：验证不同mapping产生不同的Timeloop性能
    """
    print("\n📊 测试奖励变化...")
    
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    policy = create_solution_b_policy(device=device)
    adapter = SolutionBTimeloopAdapter(device=device)
    env = SolutionBEnvironment(policy, adapter)
    
    # 配置文件
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss_4x.yaml"
    problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml"
    
    rewards = []
    
    # 测试5次不同的随机策略输出
    for trial in range(5):
        print(f"   试验 {trial + 1}/5...")
        
        try:
            # 重置环境并获取随机状态
            state = torch.randn(252, device=device)  # 每次不同的状态
            env.reset(arch_path, problem_path)
            
            # 执行阶段1
            _, reward, _, info = env.step(state)
            rewards.append(reward)
            
            print(f"     奖励: {reward:.6f}")
            
        except Exception as e:
            print(f"     失败: {e}")
            rewards.append(-1000.0)
    
    # 分析奖励变化
    if len(rewards) > 1:
        reward_std = np.std(rewards)
        reward_range = max(rewards) - min(rewards)
        
        print(f"\n   奖励统计:")
        print(f"     平均: {np.mean(rewards):.6f}")
        print(f"     标准差: {reward_std:.6f}")
        print(f"     范围: {reward_range:.6f}")
        print(f"     变化显著: {'是' if reward_std > 1e-3 else '否'}")
        
        return reward_std > 1e-3
    
    return False


if __name__ == "__main__":
    print("=" * 80)
    print("🔧 测试动态mapping和QGPO策略更新")
    print("=" * 80)
    
    # 1. 测试动态mapping生成
    mapping_dynamic = test_dynamic_mapping_generation()
    
    # 2. 测试QGPO策略更新
    policy_updated = test_qgpo_policy_updates()
    
    # 3. 测试奖励变化
    rewards_vary = test_reward_variation()
    
    # 总结
    print("\n" + "=" * 80)
    print("📋 测试结果总结")
    print("=" * 80)
    print(f"✅ 动态mapping生成: {'正常' if mapping_dynamic else '异常'}")
    print(f"✅ QGPO策略更新: {'正常' if policy_updated else '异常'}")  
    print(f"✅ 奖励动态变化: {'正常' if rewards_vary else '异常'}")
    
    if mapping_dynamic and policy_updated and rewards_vary:
        print("\n🎉 所有核心功能验证通过！QGPO算法正常工作！")
    else:
        print("\n⚠️  部分功能需要进一步修复")
    
    print("=" * 80)
