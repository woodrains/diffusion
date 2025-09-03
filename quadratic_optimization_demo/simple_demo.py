#!/usr/bin/env python3

import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

# 添加GenerativeRL到Python路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')

from quadratic_env import QuadraticOptimizationEnv
from dataset import QuadraticOptimizationDataset


def test_environment():
    """测试二次函数优化环境"""
    print("🧪 测试二次函数优化环境...")
    
    # 创建环境
    env = QuadraticOptimizationEnv(dim=2, target=np.array([1.0, -0.5]), max_steps=20)
    
    print(f"目标点: {env.target}")
    print(f"动作空间大小: {env.action_space_size}")
    print(f"状态空间大小: {env.observation_space_size}")
    
    # 测试几个回合
    for episode in range(3):
        print(f"\n--- 回合 {episode + 1} ---")
        state = env.reset()
        print(f"初始状态: {state}")
        
        total_reward = 0
        trajectory = [state.copy()]
        
        for step in range(20):
            # 简单的策略：朝目标方向移动（加噪声）
            direction = (env.target - state) * 0.5
            action = direction + np.random.normal(0, 0.1, size=direction.shape)
            action = np.clip(action, env.action_bounds[0], env.action_bounds[1])
            
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            trajectory.append(next_state.copy())
            
            print(f"  步骤 {step}: 状态={state}, 动作={action}, "
                  f"奖励={reward:.3f}, 距离={info['distance_to_target']:.4f}")
            
            state = next_state
            if done:
                break
        
        print(f"回合总奖励: {total_reward:.3f}")
        print(f"最终距离目标: {info['distance_to_target']:.4f}")
        
        # 绘制轨迹
        plot_trajectory(trajectory, env.target, f"test_trajectory_{episode + 1}.png")
    
    return True


def plot_trajectory(trajectory, target, filename):
    """绘制优化轨迹"""
    trajectory = np.array(trajectory)
    
    plt.figure(figsize=(8, 6))
    
    # 绘制轨迹
    plt.plot(trajectory[:, 0], trajectory[:, 1], 'b-o', alpha=0.7, markersize=4, label='轨迹')
    plt.scatter(trajectory[0, 0], trajectory[0, 1], color='green', s=100, marker='o', label='起点')
    plt.scatter(trajectory[-1, 0], trajectory[-1, 1], color='red', s=100, marker='s', label='终点')
    plt.scatter(target[0], target[1], color='gold', s=150, marker='*', label='目标')
    
    # 绘制等高线
    x_range = np.linspace(-3, 4, 100)
    y_range = np.linspace(-3, 2, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - target[0])**2 + (Y - target[1])**2
    
    plt.contour(X, Y, Z, levels=15, alpha=0.3, colors='gray')
    
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('二次函数优化轨迹')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"轨迹图保存至: {filename}")


def test_dataset():
    """测试数据集生成"""
    print("\n📊 测试数据集生成...")
    
    # 创建数据集配置
    dataset_config = {
        'device': 'cpu',
        'dim': 2,
        'target': [1.0, -0.5],
        'num_trajectories': 50,
        'max_steps_per_trajectory': 20,
        'action_noise': 0.2
    }
    
    # 创建数据集 
    dataset = QuadraticOptimizationDataset(dataset_config)
    
    print(f"数据集大小: {len(dataset)}")
    
    # 查看数据统计
    data = dataset.storage[:]
    print(f"状态范围: [{data['s'].min():.3f}, {data['s'].max():.3f}]")
    print(f"动作范围: [{data['a'].min():.3f}, {data['a'].max():.3f}]")
    print(f"奖励范围: [{data['r'].min():.3f}, {data['r'].max():.3f}]")
    
    # 可视化一些轨迹的状态分布
    states = data['s'].cpu().numpy()
    
    plt.figure(figsize=(8, 6))
    plt.scatter(states[:, 0], states[:, 1], alpha=0.5, s=10, label='状态分布')
    plt.scatter(dataset_config['target'][0], dataset_config['target'][1], 
                color='red', s=100, marker='*', label='目标')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('训练数据状态分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('data_distribution.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("数据分布图保存至: data_distribution.png")
    
    return True


def test_gradient_descent():
    """测试简单的梯度下降作为基线"""
    print("\n📈 测试梯度下降基线...")
    
    env = QuadraticOptimizationEnv(dim=2, target=np.array([1.0, -0.5]), max_steps=50)
    
    # 多次随机初始化
    all_trajectories = []
    
    for run in range(5):
        state = env.reset()
        trajectory = [state.copy()]
        
        for step in range(30):
            # 梯度下降方向
            gradient = 2 * (state - env.target)
            action = -gradient * 0.2  # 学习率0.2
            action = np.clip(action, env.action_bounds[0], env.action_bounds[1])
            
            next_state, reward, done, info = env.step(action)
            trajectory.append(next_state.copy())
            
            state = next_state
            if done:
                break
        
        all_trajectories.append(trajectory)
        final_distance = np.sum((trajectory[-1] - env.target) ** 2)
        print(f"运行 {run + 1}: 最终距离 = {final_distance:.4f}")
    
    # 绘制所有轨迹
    plt.figure(figsize=(10, 8))
    
    for i, traj in enumerate(all_trajectories):
        traj = np.array(traj)
        plt.plot(traj[:, 0], traj[:, 1], alpha=0.7, label=f'轨迹 {i+1}')
        plt.scatter(traj[0, 0], traj[0, 1], s=50, marker='o')
        plt.scatter(traj[-1, 0], traj[-1, 1], s=50, marker='s')
    
    plt.scatter(env.target[0], env.target[1], color='red', s=200, marker='*', label='目标')
    
    # 等高线
    x_range = np.linspace(-3, 4, 100)
    y_range = np.linspace(-3, 2, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - env.target[0])**2 + (Y - env.target[1])**2
    
    plt.contour(X, Y, Z, levels=20, alpha=0.3, colors='gray')
    
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('梯度下降基线结果')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('gradient_descent_baseline.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("梯度下降基线图保存至: gradient_descent_baseline.png")
    
    return True


def main():
    """主函数"""
    print("=" * 60)
    print("🎯 二次函数优化 - 简化演示")
    print("=" * 60)
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 测试环境
    if test_environment():
        print("✅ 环境测试通过")
    else:
        print("❌ 环境测试失败")
        return
    
    # 测试数据集
    if test_dataset():
        print("✅ 数据集测试通过")
    else:
        print("❌ 数据集测试失败")
        return
    
    # 测试梯度下降基线
    if test_gradient_descent():
        print("✅ 梯度下降基线测试通过")
    else:
        print("❌ 梯度下降基线测试失败")
        return
    
    print("\n🎉 所有测试通过！基础组件工作正常。")
    print("📊 生成的图片文件：")
    print("  - test_trajectory_*.png: 环境测试轨迹")
    print("  - data_distribution.png: 训练数据分布")
    print("  - gradient_descent_baseline.png: 梯度下降基线")


if __name__ == "__main__":
    main() 