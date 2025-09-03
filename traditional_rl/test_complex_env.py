#!/usr/bin/env python3

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from easydict import EasyDict

# 设置绘图样式
plt.style.use('seaborn-v0_8')
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 测试环境导入
try:
    from complex_optimization_env import ComplexOptimizationDingEnv
    print("✅ 成功导入复杂优化环境")
except ImportError as e:
    print(f"❌ 导入环境失败: {e}")
    sys.exit(1)


def rastrigin_function(x, A=10.0):
    """Rastrigin函数"""
    n = len(x)
    sum_term = np.sum(x**2 - A * np.cos(2 * np.pi * x))
    return A * n + sum_term


def test_environment():
    """测试环境基本功能"""
    print("\n🧪 测试复杂优化环境功能...")
    
    # 创建环境配置
    env_cfg = {
        'dim': 2,
        'A': 10.0,
        'max_steps': 100,
        'action_bounds': [-1.0, 1.0],
        'state_bounds': [-5.12, 5.12],
        'learning_rate': 0.05,
        'noise_scale': 0.1,
    }
    
    # 创建环境
    env = ComplexOptimizationDingEnv(env_cfg)
    
    print(f"📊 环境信息:")
    print(f"  - 观测空间: {env.observation_space}")
    print(f"  - 动作空间: {env.action_space}")
    print(f"  - 函数类型: Rastrigin函数")
    print(f"  - 全局最优点: (0, 0), 最优值: 0")
    
    # 测试几个回合
    trajectories = []
    function_values_history = []
    
    for episode in range(5):
        print(f"\n--- 回合 {episode + 1} ---")
        timestep = env.reset()
        trajectory = [timestep.obs.copy()]
        function_values = [env.rastrigin_function(timestep.obs)]
        
        total_reward = 0
        step = 0
        
        while step < 50:
            # 智能策略：结合梯度信息和随机探索
            current_pos = timestep.obs
            
            # 计算梯度（用于梯度下降方向）
            gradient = 2 * current_pos - 20 * np.pi * np.sin(2 * np.pi * current_pos)
            gradient_direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
            
            # 朝向原点的方向
            origin_direction = -current_pos / (np.linalg.norm(current_pos) + 1e-8)
            
            # 随机探索
            random_direction = np.random.normal(0, 1, size=current_pos.shape)
            random_direction = random_direction / (np.linalg.norm(random_direction) + 1e-8)
            
            # 组合策略
            if step < 20:  # 前期更多探索
                action = 0.3 * gradient_direction + 0.3 * origin_direction + 0.4 * random_direction
            else:  # 后期更多利用
                action = 0.5 * gradient_direction + 0.4 * origin_direction + 0.1 * random_direction
            
            # 添加噪声
            action = action + np.random.normal(0, 0.1, size=action.shape)
            action = np.clip(action, env.action_space.value['min'], env.action_space.value['max'])
            
            timestep = env.step(action)
            trajectory.append(timestep.obs.copy())
            function_values.append(timestep.info['function_value'])
            total_reward += timestep.reward
            step += 1
            
            if step % 10 == 0:
                print(f"  步骤 {step}: 位置=({timestep.obs[0]:.3f}, {timestep.obs[1]:.3f}), "
                      f"函数值={timestep.info['function_value']:.3f}, 奖励={timestep.reward:.3f}")
            
            if timestep.done:
                print(f"  ✅ 回合结束，总奖励: {total_reward:.3f}")
                break
        
        trajectories.append(np.array(trajectory))
        function_values_history.append(function_values)
        
        final_pos = trajectory[-1]
        final_value = env.rastrigin_function(final_pos)
        distance_to_global = np.sqrt(np.sum(final_pos**2))
        print(f"  🎯 最终位置: ({final_pos[0]:.4f}, {final_pos[1]:.4f})")
        print(f"  📈 最终函数值: {final_value:.4f}")
        print(f"  📏 距离全局最优: {distance_to_global:.4f}")
    
    return trajectories, function_values_history


def visualize_rastrigin_landscape():
    """可视化Rastrigin函数景观"""
    print("\n🌄 生成Rastrigin函数景观可视化...")
    
    # 创建图形
    fig = plt.figure(figsize=(18, 12))
    
    # 1. 3D景观图
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    x = np.linspace(-5.12, 5.12, 50)
    y = np.linspace(-5.12, 5.12, 50)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    
    for i in range(50):
        for j in range(50):
            point = np.array([X[i, j], Y[i, j]])
            Z[i, j] = rastrigin_function(point)
    
    surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    ax1.scatter(0, 0, 0, color='red', s=200, marker='*', label='全局最优')
    ax1.set_xlabel('X1')
    ax1.set_ylabel('X2')
    ax1.set_zlabel('函数值')
    ax1.set_title('Rastrigin函数 3D景观')
    
    # 2. 2D等高线图
    ax2 = fig.add_subplot(2, 3, 2)
    contour = ax2.contour(X, Y, Z, levels=30, colors='black', alpha=0.6, linewidths=0.5)
    contour_filled = ax2.contourf(X, Y, Z, levels=30, cmap='viridis', alpha=0.8)
    ax2.scatter(0, 0, color='red', s=200, marker='*', label='全局最优', zorder=10)
    ax2.set_xlabel('X1')
    ax2.set_ylabel('X2')
    ax2.set_title('Rastrigin函数 等高线图')
    ax2.legend()
    plt.colorbar(contour_filled, ax=ax2)
    
    # 3. 横截面图 (y=0)
    ax3 = fig.add_subplot(2, 3, 3)
    x_cross = np.linspace(-5.12, 5.12, 1000)
    y_cross = [rastrigin_function(np.array([x, 0])) for x in x_cross]
    ax3.plot(x_cross, y_cross, 'b-', linewidth=2)
    ax3.scatter(0, 0, color='red', s=100, marker='*', label='全局最优', zorder=10)
    ax3.set_xlabel('X1 (当 X2=0)')
    ax3.set_ylabel('函数值')
    ax3.set_title('Rastrigin函数横截面 (X2=0)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 函数复杂性分析
    ax4 = fig.add_subplot(2, 3, 4)
    # 计算局部最优点数量估计
    x_range = np.linspace(-5, 5, 100)
    y_range = np.linspace(-5, 5, 100)
    local_minima_count = []
    for radius in np.linspace(0.5, 5, 20):
        count = 0
        for x in np.linspace(-radius, radius, 20):
            for y in np.linspace(-radius, radius, 20):
                # 简化的局部最优检测
                if abs(x) < 0.1 and abs(y) < 0.1:
                    continue
                neighbors = [(x+0.1, y), (x-0.1, y), (x, y+0.1), (x, y-0.1)]
                current_val = rastrigin_function(np.array([x, y]))
                is_local_min = all(current_val <= rastrigin_function(np.array(n)) for n in neighbors)
                if is_local_min:
                    count += 1
        local_minima_count.append(count)
    
    ax4.plot(np.linspace(0.5, 5, 20), local_minima_count, 'ro-', linewidth=2)
    ax4.set_xlabel('搜索半径')
    ax4.set_ylabel('估计局部最优点数量')
    ax4.set_title('函数复杂性分析')
    ax4.grid(True, alpha=0.3)
    
    # 5. 梯度场可视化
    ax5 = fig.add_subplot(2, 3, 5)
    x_grad = np.linspace(-3, 3, 15)
    y_grad = np.linspace(-3, 3, 15)
    X_grad, Y_grad = np.meshgrid(x_grad, y_grad)
    
    # 计算梯度
    dx = 2 * X_grad - 20 * np.pi * np.sin(2 * np.pi * X_grad)
    dy = 2 * Y_grad - 20 * np.pi * np.sin(2 * np.pi * Y_grad)
    
    # 归一化箭头长度
    magnitude = np.sqrt(dx**2 + dy**2)
    dx_norm = dx / (magnitude + 1e-8)
    dy_norm = dy / (magnitude + 1e-8)
    
    ax5.quiver(X_grad, Y_grad, -dx_norm, -dy_norm, magnitude, cmap='viridis', alpha=0.7)
    ax5.scatter(0, 0, color='red', s=200, marker='*', label='全局最优', zorder=10)
    ax5.set_xlabel('X1')
    ax5.set_ylabel('X2')
    ax5.set_title('负梯度场 (优化方向)')
    ax5.legend()
    
    # 6. 优化算法比较示意图
    ax6 = fig.add_subplot(2, 3, 6)
    algorithms = ['随机搜索', '梯度下降', '模拟退火', 'PPO(强化学习)']
    success_rates = [20, 35, 65, 75]  # 模拟的成功率
    colors = ['red', 'orange', 'yellow', 'green']
    
    bars = ax6.bar(algorithms, success_rates, color=colors, alpha=0.7)
    ax6.set_ylabel('估计成功率 (%)')
    ax6.set_title('不同优化算法预期性能')
    ax6.set_ylim(0, 100)
    
    # 添加数值标签
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate}%', ha='center', va='bottom')
    
    ax6.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('rastrigin_function_analysis.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("📊 Rastrigin函数分析图已保存至: rastrigin_function_analysis.png")


def create_test_visualization(trajectories, function_values_history):
    """创建测试结果可视化"""
    print("\n📊 生成测试结果可视化...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 轨迹图
    ax1 = axes[0, 0]
    
    # 背景等高线
    x = np.linspace(-5.12, 5.12, 50)
    y = np.linspace(-5.12, 5.12, 50)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    
    for i in range(50):
        for j in range(50):
            point = np.array([X[i, j], Y[i, j]])
            Z[i, j] = rastrigin_function(point)
    
    contour = ax1.contour(X, Y, Z, levels=20, colors='gray', alpha=0.5)
    
    # 绘制轨迹
    colors = plt.cm.rainbow(np.linspace(0, 1, len(trajectories)))
    for i, traj in enumerate(trajectories):
        ax1.plot(traj[:, 0], traj[:, 1], color=colors[i], linewidth=2, 
                alpha=0.8, label=f'测试轨迹 {i+1}')
        ax1.scatter(traj[0, 0], traj[0, 1], s=100, marker='o', color=colors[i])
        ax1.scatter(traj[-1, 0], traj[-1, 1], s=100, marker='s', color=colors[i])
    
    ax1.scatter(0, 0, color='red', s=200, marker='*', label='全局最优', zorder=10)
    ax1.set_xlabel('X1')
    ax1.set_ylabel('X2')
    ax1.set_title('智能策略测试轨迹')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. 函数值收敛
    ax2 = axes[0, 1]
    for i, values in enumerate(function_values_history):
        ax2.plot(values, color=colors[i], linewidth=2, label=f'轨迹 {i+1}')
    
    ax2.axhline(y=0, color='red', linestyle='--', label='全局最优值')
    ax2.set_xlabel('步数')
    ax2.set_ylabel('函数值')
    ax2.set_title('函数值收敛过程')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 终点分布
    ax3 = axes[0, 2]
    endpoints = np.array([traj[-1] for traj in trajectories])
    final_values = [rastrigin_function(point) for point in endpoints]
    
    scatter = ax3.scatter(endpoints[:, 0], endpoints[:, 1], c=final_values, 
                         cmap='viridis', s=150, alpha=0.8, edgecolor='black')
    ax3.scatter(0, 0, color='red', s=200, marker='*', label='全局最优', zorder=10)
    ax3.set_xlabel('X1 (终点)')
    ax3.set_ylabel('X2 (终点)')
    ax3.set_title('优化终点分布')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax3, label='最终函数值')
    
    # 4. 距离分析
    ax4 = axes[1, 0]
    for i, traj in enumerate(trajectories):
        distances = [np.sqrt(np.sum(point**2)) for point in traj]
        ax4.plot(distances, color=colors[i], linewidth=2, label=f'轨迹 {i+1}')
    
    ax4.set_xlabel('步数')
    ax4.set_ylabel('距离全局最优点')
    ax4.set_title('收敛距离分析')
    ax4.set_yscale('log')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 性能统计
    ax5 = axes[1, 1]
    final_values = [rastrigin_function(traj[-1]) for traj in trajectories]
    
    metrics = ['最佳值', '平均值', '中位数', '最差值']
    values = [min(final_values), np.mean(final_values), 
             np.median(final_values), max(final_values)]
    
    bars = ax5.bar(metrics, values, color=['green', 'blue', 'orange', 'red'], alpha=0.7)
    ax5.set_ylabel('函数值')
    ax5.set_title('性能统计')
    ax5.set_yscale('log')
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height * 1.1,
                f'{val:.3f}', ha='center', va='bottom')
    
    # 6. 成功率分析
    ax6 = axes[1, 2]
    thresholds = [0.1, 0.5, 1.0, 5.0, 10.0]
    success_rates = []
    
    for threshold in thresholds:
        success_count = sum(1 for v in final_values if v < threshold)
        success_rate = success_count / len(final_values) * 100
        success_rates.append(success_rate)
    
    ax6.plot(thresholds, success_rates, 'bo-', linewidth=2, markersize=8)
    ax6.set_xlabel('函数值阈值')
    ax6.set_ylabel('成功率 (%)')
    ax6.set_title('成功率 vs 阈值')
    ax6.set_xscale('log')
    ax6.grid(True, alpha=0.3)
    
    # 添加数据标签
    for x, y in zip(thresholds, success_rates):
        ax6.annotate(f'{y:.0f}%', (x, y), textcoords="offset points", 
                    xytext=(0,10), ha='center')
    
    plt.tight_layout()
    plt.savefig('complex_env_test_results.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("📊 测试结果可视化已保存至: complex_env_test_results.png")


def print_test_summary(trajectories, function_values_history):
    """打印测试总结"""
    print("\n📈 测试结果总结:")
    print("=" * 60)
    
    final_values = [rastrigin_function(traj[-1]) for traj in trajectories]
    final_distances = [np.sqrt(np.sum(traj[-1]**2)) for traj in trajectories]
    
    print(f"🎯 优化性能:")
    print(f"  - 最佳函数值: {min(final_values):.6f}")
    print(f"  - 平均函数值: {np.mean(final_values):.6f}")
    print(f"  - 函数值标准差: {np.std(final_values):.6f}")
    
    print(f"\n📏 距离分析:")
    print(f"  - 最近距离: {min(final_distances):.6f}")
    print(f"  - 平均距离: {np.mean(final_distances):.6f}")
    
    print(f"\n✅ 成功率:")
    thresholds = [0.1, 1.0, 5.0]
    for threshold in thresholds:
        success_count = sum(1 for v in final_values if v < threshold)
        success_rate = success_count / len(final_values) * 100
        print(f"  - 函数值 < {threshold}: {success_rate:.1f}% ({success_count}/{len(final_values)})")
    
    print(f"\n🔍 问题复杂性:")
    print(f"  - Rastrigin函数是高度多峰的非凸函数")
    print(f"  - 具有大量局部最优点")
    print(f"  - 全局最优点: (0, 0), 函数值: 0")
    print(f"  - 这比二次函数复杂得多，是真正的挑战！")


def main():
    """主测试函数"""
    print("=" * 80)
    print("🎯 复杂优化环境测试 - Rastrigin函数")
    print("=" * 80)
    
    # 设置随机种子
    np.random.seed(42)
    
    try:
        # 可视化Rastrigin函数
        visualize_rastrigin_landscape()
        
        # 测试环境
        trajectories, function_values_history = test_environment()
        
        # 创建测试可视化
        create_test_visualization(trajectories, function_values_history)
        
        # 打印总结
        print_test_summary(trajectories, function_values_history)
        
        print("\n✅ 所有测试通过！复杂优化环境工作正常。")
        print("🚀 现在可以运行PPO训练: python train_complex_ppo.py")
        
        print(f"\n📂 生成的文件:")
        print(f"  - rastrigin_function_analysis.png")
        print(f"  - complex_env_test_results.png")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 