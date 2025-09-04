#!/usr/bin/env python3
"""
多数据多轮训练脚本
使用不同的problem配置来观察模型收敛情况
"""

import os
import sys
import torch
import numpy as np
import yaml
import tempfile
import shutil
from typing import List, Dict, Any
import matplotlib.pyplot as plt

sys.path.append('/root/GRL-tensortuing/experiment930')

from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment
from models.conditional_diffusion_policy import ConditionalDiffusionPolicy


def create_diverse_problems() -> List[Dict[str, Any]]:
    """创建多样化的problem配置"""
    problems = [
        # 小规模问题
        {
            'name': 'small_conv',
            'dims': {'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3},
            'description': '小规模卷积'
        },
        # 中等规模问题
        {
            'name': 'medium_conv',
            'dims': {'N': 1, 'K': 64, 'C': 32, 'P': 56, 'Q': 56, 'R': 3, 'S': 3},
            'description': '中等规模卷积'
        },
        # 大规模问题
        {
            'name': 'large_conv',
            'dims': {'N': 1, 'K': 256, 'C': 128, 'P': 28, 'Q': 28, 'R': 1, 'S': 1},
            'description': '大规模1x1卷积'
        },
        # 深度可分离卷积
        {
            'name': 'depthwise_conv',
            'dims': {'N': 1, 'K': 32, 'C': 32, 'P': 112, 'Q': 112, 'R': 3, 'S': 3},
            'description': '深度可分离卷积'
        },
        # 原始默认问题
        {
            'name': 'default_problem',
            'dims': {'N': 1, 'K': 192, 'C': 2160, 'P': 7, 'Q': 7, 'R': 1, 'S': 1},
            'description': '默认problem配置'
        }
    ]
    return problems


def create_problem_file(dims: Dict[str, int], temp_dir: str) -> str:
    """创建临时problem文件"""
    problem_config = {
        'problem': {
            'shape': 'cnn-layer',
            'instance': {
                'R': dims['R'], 'S': dims['S'], 'P': dims['P'], 'Q': dims['Q'],
                'N': dims['N'], 'K': dims['K'], 'C': dims['C'],
                'Wstride': 1, 'Hstride': 1, 'Wdilation': 1, 'Hdilation': 1
            }
        }
    }
    
    problem_path = os.path.join(temp_dir, 'problem.yaml')
    with open(problem_path, 'w') as f:
        yaml.dump(problem_config, f, default_flow_style=False)
    
    return problem_path


def multi_data_training():
    """多数据训练主函数"""
    print("🎯 开始多数据多轮QGPO训练")
    print("=" * 60)
    
    device = "cuda:0"
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml"
    
    # 创建训练器
    trainer = EnhancedQGPOTrainer(
        device=device,
        lr_policy=1e-4,
        lr_q=1e-3,
        batch_size=16,
        cfg_prob=0.5,  # 增加CFG概率
        cql_weight=0.2,  # 增加CQL权重
        bc_schedule="linear"
    )
    
    # 获取多样化问题配置
    problems = create_diverse_problems()
    
    # 训练统计
    training_history = {
        'rewards': [],
        'q_losses': [],
        'policy_losses': [],
        'constraint_accuracies': [],
        'problem_names': []
    }
    
    # 多轮训练
    total_iterations = 100
    iterations_per_problem = total_iterations // len(problems)
    
    for problem_idx, problem in enumerate(problems):
        print(f"\n📊 训练问题 {problem_idx+1}/{len(problems)}: {problem['description']}")
        print(f"   维度: {problem['dims']}")
        
        # 创建临时problem文件
        with tempfile.TemporaryDirectory() as temp_dir:
            problem_path = create_problem_file(problem['dims'], temp_dir)
            
            # 训练多轮
            for iteration in range(iterations_per_problem):
                global_iteration = problem_idx * iterations_per_problem + iteration
                
                # 收集经验
                collect_stats = trainer.collect_experience(
                    arch_path, problem_path, num_episodes=8
                )
                
                # 训练步骤
                train_stats = trainer.train_step()
                
                # 记录统计
                training_history['rewards'].append(collect_stats['avg_reward'])
                training_history['constraint_accuracies'].append(collect_stats['constraint_accuracy'])
                training_history['problem_names'].append(problem['name'])
                
                if 'q_loss' in train_stats:
                    training_history['q_losses'].append(train_stats['q_loss'])
                    training_history['policy_losses'].append(train_stats['policy_loss'])
                else:
                    training_history['q_losses'].append(0.0)
                    training_history['policy_losses'].append(0.0)
                
                # 每10轮打印统计
                if (iteration + 1) % 10 == 0:
                    avg_reward = np.mean(training_history['rewards'][-10:])
                    avg_q_loss = np.mean(training_history['q_losses'][-10:]) if training_history['q_losses'][-10:] else 0
                    avg_policy_loss = np.mean(training_history['policy_losses'][-10:]) if training_history['policy_losses'][-10:] else 0
                    
                    print(f"   [轮次 {iteration+1:2d}/{iterations_per_problem}] "
                          f"奖励={avg_reward:6.3f}, Q损失={avg_q_loss:.4f}, "
                          f"策略损失={avg_policy_loss:.4f}, 约束准确性={collect_stats['constraint_accuracy']:.3f}")
    
    print(f"\n✅ 多数据训练完成！总轮次: {total_iterations}")
    
    # 分析收敛情况
    analyze_convergence(training_history)
    
    return training_history


def analyze_convergence(history: Dict[str, List]):
    """分析收敛情况"""
    print("\n📈 收敛分析")
    print("=" * 60)
    
    rewards = np.array(history['rewards'])
    q_losses = np.array(history['q_losses'])
    policy_losses = np.array(history['policy_losses'])
    constraint_accs = np.array(history['constraint_accuracies'])
    
    # 统计信息
    print(f"奖励统计:")
    print(f"  初始10轮平均: {np.mean(rewards[:10]):.4f}")
    print(f"  最后10轮平均: {np.mean(rewards[-10:]):.4f}")
    print(f"  最大值: {np.max(rewards):.4f}")
    print(f"  最小值: {np.min(rewards):.4f}")
    print(f"  标准差: {np.std(rewards):.4f}")
    
    print(f"\nQ损失统计:")
    valid_q_losses = q_losses[q_losses > 0]
    if len(valid_q_losses) > 0:
        print(f"  平均Q损失: {np.mean(valid_q_losses):.6f}")
        print(f"  Q损失范围: [{np.min(valid_q_losses):.6f}, {np.max(valid_q_losses):.6f}]")
    else:
        print(f"  无有效Q损失数据")
    
    print(f"\n策略损失统计:")
    valid_policy_losses = policy_losses[policy_losses != 0]
    if len(valid_policy_losses) > 0:
        print(f"  平均策略损失: {np.mean(valid_policy_losses):.6f}")
        print(f"  策略损失范围: [{np.min(valid_policy_losses):.6f}, {np.max(valid_policy_losses):.6f}]")
    else:
        print(f"  无有效策略损失数据")
    
    print(f"\n约束准确性:")
    print(f"  平均约束准确性: {np.mean(constraint_accs):.3f}")
    print(f"  约束准确性范围: [{np.min(constraint_accs):.3f}, {np.max(constraint_accs):.3f}]")
    
    # 按问题类型分析
    print(f"\n按问题类型分析:")
    unique_problems = list(set(history['problem_names']))
    for problem in unique_problems:
        indices = [i for i, name in enumerate(history['problem_names']) if name == problem]
        problem_rewards = [rewards[i] for i in indices]
        if problem_rewards:
            print(f"  {problem}: 平均奖励={np.mean(problem_rewards):.4f}, "
                  f"标准差={np.std(problem_rewards):.4f}")
    
    # 检查收敛趋势
    if len(rewards) >= 20:
        early_rewards = np.mean(rewards[:len(rewards)//4])
        late_rewards = np.mean(rewards[-len(rewards)//4:])
        improvement = late_rewards - early_rewards
        
        print(f"\n收敛趋势:")
        print(f"  前25%平均奖励: {early_rewards:.4f}")
        print(f"  后25%平均奖励: {late_rewards:.4f}")
        print(f"  改进幅度: {improvement:.4f}")
        
        if improvement > 0.1:
            print(f"  ✅ 模型显示正向收敛趋势")
        elif improvement > -0.1:
            print(f"  ⚠️  模型收敛趋势不明显")
        else:
            print(f"  ❌ 模型可能出现性能退化")
    
    # 多样性分析
    unique_rewards = len(set([round(r, 3) for r in rewards]))
    diversity_ratio = unique_rewards / len(rewards)
    print(f"\n探索多样性:")
    print(f"  独特奖励数量: {unique_rewards}/{len(rewards)}")
    print(f"  多样性比例: {diversity_ratio:.3f}")
    
    if diversity_ratio > 0.5:
        print(f"  ✅ 策略展现良好的探索多样性")
    elif diversity_ratio > 0.1:
        print(f"  ⚠️  策略探索多样性一般")
    else:
        print(f"  ❌ 策略缺乏探索多样性，可能陷入局部最优")


if __name__ == "__main__":
    # 设置环境变量
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    
    # 运行多数据训练
    history = multi_data_training()
    
    print(f"\n🎉 训练完成！历史数据已保存。")
