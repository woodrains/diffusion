#!/usr/bin/env python3

import sys
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

# 添加GenerativeRL到Python路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')

from grl.algorithms.qgpo import QGPOAlgorithm
from grl.utils.log import log
from config import config
from dataset import create_quadratic_dataset
from quadratic_env import create_quadratic_env


def plot_optimization_trajectory(states_history, target, save_path="optimization_trajectory.png"):
    """
    绘制优化轨迹
    Arguments:
        states_history: 状态历史记录
        target: 目标点
        save_path: 保存路径
    """
    if len(states_history) == 0:
        return
    
    states_array = np.array(states_history)
    
    plt.figure(figsize=(10, 8))
    
    # 绘制轨迹
    plt.plot(states_array[:, 0], states_array[:, 1], 'b-', alpha=0.7, linewidth=2, label='优化轨迹')
    plt.scatter(states_array[0, 0], states_array[0, 1], color='green', s=100, marker='o', label='起始点')
    plt.scatter(states_array[-1, 0], states_array[-1, 1], color='red', s=100, marker='s', label='结束点')
    plt.scatter(target[0], target[1], color='gold', s=150, marker='*', label='目标点')
    
    # 绘制二次函数等高线
    x_range = np.linspace(-3, 4, 100)
    y_range = np.linspace(-3, 2, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - target[0])**2 + (Y - target[1])**2
    
    contours = plt.contour(X, Y, Z, levels=20, alpha=0.3, colors='gray')
    plt.clabel(contours, inline=True, fontsize=8)
    
    plt.xlabel('参数 X1')
    plt.ylabel('参数 X2')
    plt.title('QGPO二次函数优化轨迹')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"优化轨迹图保存至: {save_path}")


def evaluate_and_visualize(qgpo_algorithm, config, episode_num=5):
    """
    评估训练好的模型并可视化结果
    Arguments:
        qgpo_algorithm: 训练好的QGPO算法实例
        config: 配置
        episode_num: 评估回合数
    """
    print("\n开始评估训练好的模型...")
    
    # 部署智能体
    agent = qgpo_algorithm.deploy()
    
    # 创建环境
    env = create_quadratic_env(config.deploy.env)
    
    all_trajectories = []
    
    for episode in range(episode_num):
        print(f"\n评估回合 {episode + 1}/{episode_num}")
        
        state = env.reset()
        states_history = [state.copy()]
        total_return = 0.0
        step_count = 0
        
        done = False
        while not done and step_count < config.deploy.num_deploy_steps:
            # 策略输出动作
            action = agent.act(state)
            if isinstance(action, torch.Tensor):
                action = action.cpu().detach().numpy()
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            states_history.append(next_state.copy())
            total_return += reward
            
            print(f"步骤 {step_count}: 状态={state:.3f}, 动作={action:.3f}, "
                  f"奖励={reward:.3f}, 距离目标={info['distance_to_target']:.4f}")
            
            state = next_state
            step_count += 1
        
        all_trajectories.append(states_history)
        
        final_distance = info['distance_to_target']
        print(f"回合 {episode + 1} 完成:")
        print(f"  总回报: {total_return:.3f}")
        print(f"  最终距离目标: {final_distance:.4f}")
        print(f"  最终状态: {state}")
        print(f"  目标状态: {info['target']}")
        
        # 保存轨迹图
        plot_optimization_trajectory(
            states_history, 
            info['target'], 
            f"trajectory_episode_{episode + 1}.png"
        )
    
    return all_trajectories


def quadratic_qgpo_demo():
    """
    二次函数优化QGPO演示主函数
    """
    print("🚀 开始二次函数优化QGPO演示")
    print(f"使用设备: {config.train.device}")
    print(f"目标点: {config.train.simulator.args.target}")
    
    # 创建数据集
    print("\n📊 创建训练数据集...")
    dataset = create_quadratic_dataset(config)
    
    # 创建QGPO算法实例
    print("\n🧠 初始化QGPO算法...")
    qgpo = QGPOAlgorithm(
        config=config,
        dataset=dataset
    )
    
    # 训练模型
    print("\n🔥 开始训练...")
    try:
        qgpo.train()
        print("✅ 训练完成!")
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        return
    
    # 评估和可视化
    print("\n📈 评估和可视化结果...")
    try:
        trajectories = evaluate_and_visualize(qgpo, config, episode_num=3)
        print("✅ 评估完成!")
        
        # 打印最终统计
        print("\n📊 最终统计:")
        env = create_quadratic_env(config.deploy.env)
        target = env.target
        
        for i, traj in enumerate(trajectories):
            final_state = traj[-1]
            final_distance = np.sum((final_state - target) ** 2)
            print(f"  轨迹 {i+1}: 最终距离目标 = {final_distance:.4f}")
        
        avg_final_distance = np.mean([
            np.sum((traj[-1] - target) ** 2) for traj in trajectories
        ])
        print(f"  平均最终距离: {avg_final_distance:.4f}")
        
    except Exception as e:
        print(f"❌ 评估过程中出现错误: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("🎯 二次函数优化 - QGPO算法演示")
    print("目标：使用扩散模型找到二次函数的最小值")
    print("=" * 60)
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 运行演示
    quadratic_qgpo_demo()
    
    print("\n🎉 演示完成！请查看生成的轨迹图。") 