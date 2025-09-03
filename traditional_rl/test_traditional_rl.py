#!/usr/bin/env python3

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from easydict import EasyDict

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 测试环境导入
try:
    from traditional_rl_env import QuadraticOptimizationDingEnv
    print("✅ 成功导入DI-engine环境")
except ImportError as e:
    print(f"❌ 导入DI-engine环境失败: {e}")
    sys.exit(1)


def test_environment():
    """测试环境基本功能"""
    print("\n🧪 测试环境基本功能...")
    
    # 创建环境配置
    env_cfg = {
        'dim': 2,
        'target': [1.0, -0.5],
        'max_steps': 50,
        'action_bounds': [-2.0, 2.0],
        'state_bounds': [-5.0, 5.0],
        'learning_rate': 0.1,
    }
    
    # 创建环境
    env = QuadraticOptimizationDingEnv(env_cfg)
    
    print(f"📊 环境信息:")
    print(f"  - 观测空间: {env.observation_space}")
    print(f"  - 动作空间: {env.action_space}")
    print(f"  - 目标点: {env.target}")
    
    # 测试几个回合
    trajectories = []
    
    for episode in range(3):
        print(f"\n--- 回合 {episode + 1} ---")
        timestep = env.reset()
        trajectory = [timestep.obs.copy()]
        
        total_reward = 0
        step = 0
        
        while step < 30:
            # 简单策略：朝目标方向移动（加噪声）
            current_pos = timestep.obs
            direction = (env.target - current_pos) * 0.5
            noise = np.random.normal(0, 0.1, size=direction.shape)
            action = direction + noise
            action = np.clip(action, env.action_space.value['min'], env.action_space.value['max'])
            
            timestep = env.step(action)
            trajectory.append(timestep.obs.copy())
            total_reward += timestep.reward
            step += 1
            
            print(f"  步骤 {step}: 位置={timestep.obs}, 奖励={timestep.reward:.3f}, "
                  f"距离={timestep.info['distance_to_target']:.4f}")
            
            if timestep.done:
                print(f"  ✅ 回合结束，总奖励: {total_reward:.3f}")
                break
        
        trajectories.append(np.array(trajectory))
    
    return trajectories


def create_comparison_visualization(trajectories):
    """创建对比可视化"""
    print("\n📊 生成对比可视化...")
    
    target = np.array([1.0, -0.5])
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 简单策略轨迹
    ax1 = axes[0, 0]
    colors = ['blue', 'green', 'orange']
    
    for i, traj in enumerate(trajectories):
        color = colors[i % len(colors)]
        ax1.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.7, 
                label=f'简单策略轨迹 {i+1}', linewidth=2)
        ax1.scatter(traj[0, 0], traj[0, 1], s=100, marker='o', color=color, alpha=0.8)
        ax1.scatter(traj[-1, 0], traj[-1, 1], s=100, marker='s', color=color, alpha=0.8)
    
    # 等高线
    x_range = np.linspace(-3, 4, 100)
    y_range = np.linspace(-3, 2, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - target[0])**2 + (Y - target[1])**2
    
    ax1.contour(X, Y, Z, levels=20, alpha=0.3, colors='gray')
    ax1.scatter(target[0], target[1], color='red', s=200, marker='*', 
               label='目标点', zorder=10, edgecolor='black', linewidth=2)
    ax1.set_xlabel('X1')
    ax1.set_ylabel('X2')
    ax1.set_title('简单策略优化轨迹')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-3, 4)
    ax1.set_ylim(-3, 2)
    
    # 2. 与梯度下降对比
    ax2 = axes[0, 1]
    
    # 简单策略最佳轨迹
    if trajectories:
        best_traj = trajectories[0]
        ax2.plot(best_traj[:, 0], best_traj[:, 1], 'b-', linewidth=3, 
                label='简单策略', alpha=0.8)
        ax2.scatter(best_traj[0, 0], best_traj[0, 1], s=120, marker='o', 
                   color='blue', edgecolor='black')
        ax2.scatter(best_traj[-1, 0], best_traj[-1, 1], s=120, marker='s', 
                   color='blue', edgecolor='black')
    
    # 梯度下降轨迹
    np.random.seed(42)
    gd_start = np.random.uniform(-3, 3, 2)
    gd_traj = [gd_start.copy()]
    current = gd_start.copy()
    
    for step in range(30):
        gradient = 2 * (current - target)
        current = current - gradient * 0.2
        current = np.clip(current, -5, 5)
        gd_traj.append(current.copy())
        
        if np.sum((current - target) ** 2) < 0.01:
            break
    
    gd_traj = np.array(gd_traj)
    ax2.plot(gd_traj[:, 0], gd_traj[:, 1], 'r--', linewidth=3, 
            label='梯度下降', alpha=0.8)
    ax2.scatter(gd_traj[0, 0], gd_traj[0, 1], s=120, marker='o', 
               color='red', edgecolor='black')
    ax2.scatter(gd_traj[-1, 0], gd_traj[-1, 1], s=120, marker='s', 
               color='red', edgecolor='black')
    
    ax2.contour(X, Y, Z, levels=20, alpha=0.3, colors='gray')
    ax2.scatter(target[0], target[1], color='red', s=200, marker='*', 
               label='目标点', zorder=10, edgecolor='black', linewidth=2)
    ax2.set_xlabel('X1')
    ax2.set_ylabel('X2')
    ax2.set_title('简单策略 vs 梯度下降对比')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-3, 4)
    ax2.set_ylim(-3, 2)
    
    # 3. 收敛性分析
    ax3 = axes[1, 0]
    for i, traj in enumerate(trajectories):
        distances = [np.sum((point - target) ** 2) for point in traj]
        ax3.plot(distances, color=colors[i], label=f'简单策略轨迹 {i+1}', linewidth=2)
    
    # 梯度下降收敛
    gd_distances = [np.sum((point - target) ** 2) for point in gd_traj]
    ax3.plot(gd_distances, 'r--', linewidth=3, label='梯度下降', alpha=0.8)
    
    ax3.set_xlabel('步数')
    ax3.set_ylabel('距离目标的平方距离')
    ax3.set_title('收敛性比较')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # 4. 性能对比总结
    ax4 = axes[1, 1]
    methods = ['简单策略', '梯度下降']
    
    if trajectories:
        simple_final_dist = np.sum((trajectories[0][-1] - target) ** 2)
        simple_steps = len(trajectories[0])
    else:
        simple_final_dist = 1.0
        simple_steps = 50
        
    gd_final_dist = np.sum((gd_traj[-1] - target) ** 2)
    gd_steps = len(gd_traj)
    
    final_distances = [simple_final_dist, gd_final_dist]
    steps_taken = [simple_steps, gd_steps]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, final_distances, width, label='最终距离', 
                   alpha=0.8, color=['blue', 'red'])
    bars2 = ax4.bar(x + width/2, [s/50 for s in steps_taken], width, 
                   label='步数(归一化)', alpha=0.6, color=['lightblue', 'lightcoral'])
    
    ax4.set_xlabel('方法')
    ax4.set_ylabel('性能指标')
    ax4.set_title('性能对比总结')
    ax4.set_xticks(x)
    ax4.set_xticklabels(methods)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('test_traditional_rl_results.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("📊 测试可视化结果已保存至: test_traditional_rl_results.png")
    
    # 打印结果总结
    print("\n📈 测试结果总结:")
    print("=" * 50)
    if trajectories:
        final_distance = np.sum((trajectories[0][-1] - target) ** 2)
        print(f"🎯 简单策略最终距离目标: {final_distance:.6f}")
        print(f"📏 简单策略使用步数: {len(trajectories[0])}")
    
    print(f"🎯 梯度下降最终距离目标: {gd_final_dist:.6f}")
    print(f"📏 梯度下降使用步数: {gd_steps}")


def main():
    """主测试函数"""
    print("=" * 60)
    print("🎯 传统强化学习环境测试")
    print("=" * 60)
    
    # 设置随机种子
    np.random.seed(42)
    
    try:
        # 测试环境
        trajectories = test_environment()
        
        # 创建可视化
        create_comparison_visualization(trajectories)
        
        print("\n✅ 所有测试通过！环境工作正常。")
        print("🚀 现在可以运行完整的PPO训练: python train_ppo_traditional.py")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 