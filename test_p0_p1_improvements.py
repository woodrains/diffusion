#!/usr/bin/env python3
"""
快速测试P0+P1改进效果
验证baseline对比评估和奖励增强是否正常工作
"""

import os
import sys
import torch
import numpy as np
import yaml
import tempfile

sys.path.append('/root/GRL-tensortuing/experiment930')

from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment
from adapters.soter_eyeriss_output import EnhancedEyerissOutputAdapter
from models.conditional_diffusion_policy import ConditionalDiffusionPolicy


def test_p0_p1_improvements():
    """测试P0+P1改进效果"""
    print("🔬 快速测试P0+P1改进效果")
    print("=" * 60)
    
    device = "cuda:0"
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml"
    
    # 创建训练器（快速版本）
    trainer = EnhancedQGPOTrainer(
        device=device,
        lr_policy=1e-4,
        lr_q=1e-3,
        batch_size=8,  # 小批量
        cfg_prob=0.5,
        cql_weight=0.2,
        bc_schedule="linear"
    )
    
    # 测试问题（选择一个简单的）
    test_problem = {
        'name': 'test_small_conv',
        'dims': {'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3},
        'description': '测试小规模卷积'
    }
    
    print(f"📊 测试问题: {test_problem['description']}")
    print(f"   维度: {test_problem['dims']}")
    
    # 创建临时problem文件
    with tempfile.TemporaryDirectory() as temp_dir:
        problem_config = {
            'problem': {
                'shape': 'cnn-layer',
                'instance': {
                    'R': test_problem['dims']['R'], 'S': test_problem['dims']['S'], 
                    'P': test_problem['dims']['P'], 'Q': test_problem['dims']['Q'],
                    'N': test_problem['dims']['N'], 'K': test_problem['dims']['K'], 
                    'C': test_problem['dims']['C'],
                    'Wstride': 1, 'Hstride': 1, 'Wdilation': 1, 'Hdilation': 1
                }
            }
        }
        
        problem_path = os.path.join(temp_dir, 'problem.yaml')
        with open(problem_path, 'w') as f:
            yaml.dump(problem_config, f, default_flow_style=False)
        
        # 1. 测试P1奖励增强：快速收集几个样本
        print(f"\n🎯 P1测试：验证奖励增强效果")
        print(f"-" * 40)
        
        collect_stats = trainer.collect_experience(
            arch_path, problem_path, num_episodes=3  # 快速测试
        )
        
        print(f"P1奖励增强验证:")
        print(f"  平均奖励: {collect_stats['avg_reward']:.3f}")
        print(f"  约束准确性: {collect_stats['constraint_accuracy']:.3f}")
        print(f"  缓冲区大小: {collect_stats['buffer_size']}")
        
        # 2. 测试P0 baseline对比
        print(f"\n🎯 P0测试：验证baseline对比评估")
        print(f"-" * 40)
        
        # 初始化环境和适配器
        # 注意：SolutionBEnvironment需要policy和adapter参数
        adapter = SolutionBTimeloopAdapter()
        solution_b_env = SolutionBEnvironment(
            policy=trainer.policy,  # 使用训练器的策略
            adapter=adapter
        )
        
        soter_adapter = EnhancedEyerissOutputAdapter(
            in_config_dir="/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config",
            arch_file="eyeriss",
            device="cuda:0"
        )
        
        # 评估我方策略（1次）
        print(f"   🤖 评估我方策略...")
        try:
            state = solution_b_env.reset(arch_path, problem_path)
            
            with torch.no_grad():
                # 使用正确的策略调用方式
                policy_output = trainer.policy(
                    state.unsqueeze(0),
                    training=False,
                    cfg_guidance=False
                )
                policy_action = policy_output
            
            next_state, reward, done, info = solution_b_env.step(state, external_output=policy_action)
            
            # 从info中获取metrics
            metrics = info.get('metrics', {})
            policy_metrics = {
                'util': metrics.get('utilization', 0),
                'energy': metrics.get('energy', 0),
                'edp': metrics.get('edp', 0),
                'reward': reward
            }
            
            print(f"     我方结果: Util={policy_metrics['util']:.3f}, "
                  f"Energy={policy_metrics['energy']:.0f}, Reward={policy_metrics['reward']:.3f}")
            
        except Exception as e:
            print(f"     我方策略评估失败: {e}")
            policy_metrics = {'util': 0, 'energy': 0, 'edp': 0, 'reward': -1000}
        
        # 评估Soter baseline（1次）
        print(f"   📚 评估Soter baseline...")
        try:
            # 生成Soter风格的解
            dimension_list = [test_problem['dims'][k] for k in ['N','K','C','P','Q','R','S']]
            soter_solution = generate_simple_soter_solution(dimension_list)
            
            soter_result = soter_adapter.write_configs_for_solution(
                workdir=temp_dir,
                dimension=dimension_list,
                final_trg_seq=soter_solution,
                problem_override_path=problem_path
            )
            
            soter_metrics = {
                'util': soter_result['metrics'].get('utilization', 0),
                'energy': soter_result['metrics'].get('energy', 0),
                'edp': soter_result['metrics'].get('edp', 0),
                'reward': soter_result['reward']
            }
            
            print(f"     Soter结果: Util={soter_metrics['util']:.3f}, "
                  f"Energy={soter_metrics['energy']:.0f}, Reward={soter_metrics['reward']:.3f}")
            
        except Exception as e:
            print(f"     Soter baseline评估失败: {e}")
            soter_metrics = {'util': 0, 'energy': 0, 'edp': 0, 'reward': -1000}
        
        # P0对比分析
        if policy_metrics['reward'] > -1000 and soter_metrics['reward'] > -1000:
            delta_util = policy_metrics['util'] - soter_metrics['util']
            delta_energy = policy_metrics['energy'] - soter_metrics['energy']
            delta_reward = policy_metrics['reward'] - soter_metrics['reward']
            
            print(f"\n📈 P0对比结果:")
            print(f"   ΔUtilization: {delta_util:+.3f}")
            print(f"   ΔEnergy: {delta_energy:+.0f} (负值更好)")
            print(f"   ΔReward: {delta_reward:+.3f}")
            
            energy_win = delta_energy < 0
            util_win = delta_util > 0
            overall_win = delta_reward > 0
            
            print(f"   胜负判定: Energy={energy_win}, Util={util_win}, Overall={overall_win}")
            
            if overall_win:
                print(f"   ✅ 我方策略在该问题上优于Soter baseline")
            else:
                print(f"   ❌ 我方策略在该问题上未超过Soter baseline")
        else:
            print(f"   ❌ 对比测试失败，无法计算差值")
    
    print(f"\n✅ P0+P1快速测试完成")
    return True


def generate_simple_soter_solution(dimension_list) -> np.ndarray:
    """生成简化的Soter风格解序列"""
    N, K, C, P, Q, R, S = dimension_list
    
    # 简化的解序列：[42, 16]
    solution = np.ones((42, 16), dtype=np.int32)
    
    # 设置order序列（6层 × 7维度）
    for level in range(6):
        start = level * 7
        solution[start:start+7, 0] = np.arange(7)
    
    # 保守的tiling策略
    # Level 0-2: 小buffer，factors=1（已经是默认值）
    
    # Level 3: DummyBuffer，适度tiling
    solution[21:28, 1] = min(R, 2)  # R
    solution[21:28, 2] = min(S, 2)  # S
    solution[21:28, 6] = min(K, 4)  # K
    solution[21:28, 7] = min(C, 2)  # C
    
    # Level 4: GlobalBuffer
    solution[28:35, 3] = min(P, 4)  # P
    solution[28:35, 4] = min(Q, 4)  # Q
    solution[28:35, 6] = min(K // min(K, 4), 4)  # K
    solution[28:35, 7] = min(C // min(C, 2), 4)  # C
    
    # Level 5: DRAM，剩余factors
    solution[35:42, 1] = max(1, R // min(R, 2))
    solution[35:42, 2] = max(1, S // min(S, 2))
    solution[35:42, 3] = max(1, P // min(P, 4))
    solution[35:42, 4] = max(1, Q // min(Q, 4))
    solution[35:42, 5] = N
    solution[35:42, 6] = max(1, K // (min(K, 4) * min(K // min(K, 4), 4)))
    solution[35:42, 7] = max(1, C // (min(C, 2) * min(C // min(C, 2), 4)))
    
    return solution.reshape(1, 42, 16)


if __name__ == "__main__":
    # 设置环境变量
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    
    # 运行快速测试
    test_p0_p1_improvements()
