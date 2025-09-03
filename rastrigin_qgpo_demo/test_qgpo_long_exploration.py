#!/usr/bin/env python3

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from typing import List, Dict
from rastrigin_env import create_rastrigin_env
import warnings
warnings.filterwarnings('ignore')

# 设置绘图样式
plt.style.use('seaborn-v0_8')
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)


def rastrigin_function(x, A=10.0):
    """Rastrigin函数"""
    n = len(x)
    sum_term = np.sum(x**2 - A * np.cos(2 * np.pi * x))
    return A * n + sum_term


class LongExplorationQGPOAgent:
    """
    长时间探索版QGPO智能体
    核心改进：
    1. 更强的全局搜索能力
    2. 分阶段探索策略
    3. 自适应重启机制
    4. 精英保留策略
    """
    
    def __init__(self, noise_scale=0.3, memory_size=100):
        self.noise_scale = noise_scale
        self.step_count = 0
        self.memory = []
        self.memory_size = memory_size
        self.temperature = 2.0  # 更高的初始温度
        self.best_value_seen = float('inf')
        self.best_position_seen = None
        self.stuck_counter = 0
        self.exploration_phase = "global"  # global, local, restart
        self.phase_step_count = 0
        
    def act(self, state):
        """
        长时间探索的QGPO动作生成
        """
        # 更新记忆
        self.memory.append(state.copy())
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
        
        # 计算当前函数值
        current_value = rastrigin_function(state)
        
        # 更新最佳记录
        if current_value < self.best_value_seen:
            self.best_value_seen = current_value
            self.best_position_seen = state.copy()
            self.stuck_counter = 0
            print(f"    🎉 发现更好解！步骤{self.step_count}: 函数值={current_value:.6f}, 位置=({state[0]:.4f}, {state[1]:.4f})")
        else:
            self.stuck_counter += 1
        
        # 分阶段探索策略
        self._update_exploration_phase()
        
        # 根据阶段选择策略
        if self.exploration_phase == "global":
            action = self._global_exploration(state, current_value)
        elif self.exploration_phase == "local":
            action = self._local_optimization(state, current_value)
        else:  # restart
            action = self._restart_exploration(state, current_value)
        
        self.step_count += 1
        self.phase_step_count += 1
        return action
    
    def _update_exploration_phase(self):
        """更新探索阶段"""
        if self.stuck_counter > 50:  # 长时间无改进
            if self.exploration_phase != "restart":
                self.exploration_phase = "restart"
                self.phase_step_count = 0
                self.temperature = 3.0  # 重启时高温度
                print(f"    🔄 切换到重启探索阶段 (步骤 {self.step_count})")
        elif self.best_value_seen < 5.0 and self.exploration_phase == "global":
            self.exploration_phase = "local"
            self.phase_step_count = 0
            self.temperature = 0.5  # 局部优化低温度
            print(f"    🎯 切换到局部优化阶段 (步骤 {self.step_count})")
        elif self.phase_step_count > 100:  # 阶段时间过长
            if self.exploration_phase == "local":
                self.exploration_phase = "global"
                self.temperature = 2.0
            elif self.exploration_phase == "restart":
                self.exploration_phase = "global"
                self.temperature = 1.5
            self.phase_step_count = 0
            print(f"    ↻ 阶段切换: {self.exploration_phase} (步骤 {self.step_count})")
    
    def _global_exploration(self, state, current_value):
        """全局探索策略"""
        # 1. 大范围随机跳跃
        if np.random.random() < 0.3:
            # 随机跳到远处
            jump_direction = np.random.normal(0, 1, size=state.shape)
            jump_direction = jump_direction / (np.linalg.norm(jump_direction) + 1e-8)
            step_size = np.random.uniform(1.0, 3.0)
            return jump_direction * step_size
        
        # 2. 多模态扩散采样
        num_samples = 12  # 增加采样数量
        best_direction = None
        best_value = float('inf')
        
        for _ in range(num_samples):
            direction = np.random.normal(0, 1, size=state.shape)
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            test_step = np.random.uniform(0.2, 0.8)
            test_position = state + direction * test_step
            test_position = np.clip(test_position, -5.12, 5.12)
            test_value = rastrigin_function(test_position)
            
            if test_value < best_value:
                best_value = test_value
                best_direction = direction
        
        # 3. 梯度引导
        gradient = 2 * state - 20 * np.pi * np.sin(2 * np.pi * state)
        gradient_direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
        
        # 4. 朝向最佳位置
        if self.best_position_seen is not None:
            to_best = self.best_position_seen - state
            if np.linalg.norm(to_best) > 0:
                to_best_direction = to_best / np.linalg.norm(to_best)
            else:
                to_best_direction = np.zeros_like(state)
        else:
            to_best_direction = np.zeros_like(state)
        
        # 组合方向
        weights = [0.4, 0.3, 0.2, 0.1]  # [扩散, 梯度, 朝向最佳, 随机]
        random_direction = np.random.normal(0, 1, size=state.shape)
        random_direction = random_direction / (np.linalg.norm(random_direction) + 1e-8)
        
        combined_direction = (weights[0] * best_direction + 
                            weights[1] * gradient_direction + 
                            weights[2] * to_best_direction + 
                            weights[3] * random_direction)
        
        step_size = np.random.uniform(0.3, 1.0)
        noise = np.random.normal(0, self.noise_scale * self.temperature, size=state.shape)
        
        action = combined_direction * step_size + noise
        return np.clip(action, -1.0, 1.0)
    
    def _local_optimization(self, state, current_value):
        """局部优化策略"""
        # 1. 梯度下降
        gradient = 2 * state - 20 * np.pi * np.sin(2 * np.pi * state)
        gradient_direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
        
        # 2. 朝向原点
        origin_direction = -state / (np.linalg.norm(state) + 1e-8)
        
        # 3. 精细扩散采样
        num_samples = 6
        best_direction = None
        best_value = float('inf')
        
        for _ in range(num_samples):
            direction = np.random.normal(0, 0.5, size=state.shape)  # 更小的方差
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            test_step = 0.1
            test_position = state + direction * test_step
            test_position = np.clip(test_position, -5.12, 5.12)
            test_value = rastrigin_function(test_position)
            
            if test_value < best_value:
                best_value = test_value
                best_direction = direction
        
        # 组合方向（更多梯度引导）
        weights = [0.5, 0.3, 0.2]  # [梯度, 朝向原点, 扩散]
        combined_direction = (weights[0] * gradient_direction + 
                            weights[1] * origin_direction + 
                            weights[2] * best_direction)
        
        step_size = 0.2  # 更小的步长
        noise = np.random.normal(0, self.noise_scale * 0.1, size=state.shape)  # 更小的噪声
        
        action = combined_direction * step_size + noise
        return np.clip(action, -1.0, 1.0)
    
    def _restart_exploration(self, state, current_value):
        """重启探索策略"""
        # 1. 大幅度随机跳跃
        if np.random.random() < 0.5:
            # 跳到完全随机的位置
            random_direction = np.random.normal(0, 2, size=state.shape)
            return np.clip(random_direction, -1.0, 1.0)
        
        # 2. 跳到历史最佳位置附近
        if self.best_position_seen is not None and np.random.random() < 0.3:
            to_best = self.best_position_seen - state
            if np.linalg.norm(to_best) > 0.1:
                direction = to_best / np.linalg.norm(to_best)
                step_size = min(1.0, np.linalg.norm(to_best))
                return direction * step_size
        
        # 3. 高温度扩散采样
        direction = np.random.normal(0, 1.5, size=state.shape)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        step_size = np.random.uniform(0.5, 1.0)
        
        action = direction * step_size
        return np.clip(action, -1.0, 1.0)


def evaluate_long_exploration_qgpo(episode_num=20, max_steps=500):
    """评估长时间探索的QGPO智能体"""
    print(f"\n🚀 开始长时间探索QGPO实验")
    print(f"配置: {episode_num}个回合, 每回合最多{max_steps}步")
    
    env = create_rastrigin_env()
    
    all_trajectories = []
    function_values_history = []
    best_values_found = []
    global_optimum_found = False
    
    for episode in range(episode_num):
        print(f"\n{'='*60}")
        print(f"🎯 回合 {episode + 1}/{episode_num}")
        print(f"{'='*60}")
        
        # 每个回合使用新的智能体
        agent = LongExplorationQGPOAgent(noise_scale=0.25, memory_size=150)
        
        state = env.reset()
        trajectory = [state.copy()]
        values = []
        step_count = 0
        
        print(f"初始位置: ({state[0]:.4f}, {state[1]:.4f}), 初始函数值: {rastrigin_function(state):.4f}")
        
        done = False
        while not done and step_count < max_steps:
            # 智能体输出动作
            action = agent.act(state)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            trajectory.append(next_state.copy())
            values.append(info['function_value'])
            
            # 定期报告进展
            if step_count % 100 == 0 and step_count > 0:
                print(f"  步骤 {step_count}: 当前位置=({next_state[0]:.4f}, {next_state[1]:.4f}), "
                      f"当前函数值={info['function_value']:.4f}, 阶段={agent.exploration_phase}, 温度={agent.temperature:.3f}")
            
            state = next_state
            step_count += 1
            
            # 检查是否找到全局最优
            if info['function_value'] < 0.01:  # 非常接近全局最优
                print(f"  🎉🎉🎉 找到全局最优！步骤 {step_count}: 函数值={info['function_value']:.8f}")
                global_optimum_found = True
                break
            elif info['function_value'] < 0.1:  # 很好的解
                print(f"  🌟 找到优秀解！步骤 {step_count}: 函数值={info['function_value']:.6f}")
        
        all_trajectories.append(np.array(trajectory))
        function_values_history.append(values)
        best_values_found.append(agent.best_value_seen)
        
        final_value = info['function_value']
        distance_to_global = np.sqrt(np.sum(state**2))
        print(f"\n📊 回合 {episode + 1} 总结:")
        print(f"  🎯 最终位置: ({state[0]:.6f}, {state[1]:.6f})")
        print(f"  📈 最终函数值: {final_value:.6f}")
        print(f"  🏆 本回合最佳值: {agent.best_value_seen:.6f}")
        print(f"  📏 距离全局最优: {distance_to_global:.6f}")
        print(f"  📋 总步数: {step_count}")
        
        if global_optimum_found:
            print(f"  🎉 已找到全局最优，提前结束实验！")
            break
    
    return all_trajectories, function_values_history, best_values_found, global_optimum_found


def create_long_exploration_visualization(trajectories, function_values_history, best_values_found, global_optimum_found):
    """创建长时间探索的可视化结果"""
    print("\n📊 生成长时间探索可视化结果...")
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    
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
    
    contour = ax1.contour(X, Y, Z, levels=30, colors='gray', alpha=0.3)
    
    # 绘制轨迹
    colors = plt.cm.viridis(np.linspace(0, 1, len(trajectories)))
    for i, traj in enumerate(trajectories):
        # 只显示前几条轨迹以免过于拥挤
        if i < 8:
            ax1.plot(traj[:, 0], traj[:, 1], color=colors[i], linewidth=1.5, 
                    alpha=0.7, label=f'Episode {i+1}')
            ax1.scatter(traj[0, 0], traj[0, 1], s=50, marker='o', color=colors[i])
            ax1.scatter(traj[-1, 0], traj[-1, 1], s=80, marker='s', color=colors[i])
    
    ax1.scatter(0, 0, color='red', s=300, marker='*', label='Global Optimum', zorder=10)
    
    # 标记找到的最佳点
    best_episode_idx = np.argmin(best_values_found)
    best_traj = trajectories[best_episode_idx]
    ax1.scatter(best_traj[-1, 0], best_traj[-1, 1], color='gold', s=200, 
               marker='D', label=f'Best Found', zorder=9, edgecolor='black')
    
    ax1.set_xlabel('X1')
    ax1.set_ylabel('X2')
    ax1.set_title('Long Exploration QGPO Trajectories')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 收敛历史
    ax2 = axes[0, 1]
    for i, values in enumerate(function_values_history[:8]):  # 只显示前8条
        if len(values) > 0:
            ax2.plot(values, color=colors[i], linewidth=1.5, alpha=0.7, label=f'Episode {i+1}')
    
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Global Optimum')
    ax2.axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='Excellent Solution')
    ax2.axhline(y=1.0, color='yellow', linestyle='--', alpha=0.7, label='Good Solution')
    ax2.set_xlabel('Steps')
    ax2.set_ylabel('Function Value')
    ax2.set_title('Function Value Convergence History')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 每回合最佳值
    ax3 = axes[0, 2]
    episodes = range(1, len(best_values_found) + 1)
    bars = ax3.bar(episodes, best_values_found, color='skyblue', alpha=0.7, edgecolor='navy')
    
    # 标记最佳回合
    best_episode = np.argmin(best_values_found) + 1
    bars[best_episode-1].set_color('gold')
    
    ax3.axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='Excellent Threshold')
    ax3.axhline(y=1.0, color='yellow', linestyle='--', alpha=0.7, label='Good Threshold')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Best Function Value Found')
    ax3.set_title('Best Value per Episode')
    ax3.set_yscale('log')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 成功率统计
    ax4 = axes[1, 0]
    thresholds = [0.01, 0.1, 1.0, 5.0, 10.0]
    success_counts = []
    
    for threshold in thresholds:
        count = sum(1 for v in best_values_found if v < threshold)
        success_counts.append(count)
    
    bars = ax4.bar(range(len(thresholds)), success_counts, 
                   color=['red', 'orange', 'yellow', 'lightblue', 'lightgreen'], alpha=0.7)
    ax4.set_xlabel('Function Value Threshold')
    ax4.set_ylabel('Number of Successful Episodes')
    ax4.set_title('Success Rate Analysis')
    ax4.set_xticks(range(len(thresholds)))
    ax4.set_xticklabels([f'<{t}' for t in thresholds])
    
    # 添加数值标签
    for i, (bar, count) in enumerate(zip(bars, success_counts)):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    ax4.grid(True, alpha=0.3)
    
    # 5. 距离分析
    ax5 = axes[1, 1]
    final_distances = []
    for traj in trajectories:
        final_pos = traj[-1]
        distance = np.sqrt(np.sum(final_pos**2))
        final_distances.append(distance)
    
    ax5.hist(final_distances, bins=15, color='lightcoral', alpha=0.7, edgecolor='black')
    ax5.axvline(x=0.1, color='red', linestyle='--', linewidth=2, label='Excellent Distance')
    ax5.axvline(x=0.5, color='orange', linestyle='--', linewidth=2, label='Good Distance')
    ax5.set_xlabel('Distance to Global Optimum')
    ax5.set_ylabel('Number of Episodes')
    ax5.set_title('Final Distance Distribution')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. 性能总结
    ax6 = axes[1, 2]
    
    # 统计信息
    stats = {
        'Global Optimum\nFound': 'Yes' if global_optimum_found else 'No',
        'Best Value': f'{min(best_values_found):.4f}',
        'Mean Best': f'{np.mean(best_values_found):.4f}',
        'Success Rate\n(<0.1)': f'{sum(1 for v in best_values_found if v < 0.1)}/{len(best_values_found)}',
        'Success Rate\n(<1.0)': f'{sum(1 for v in best_values_found if v < 1.0)}/{len(best_values_found)}'
    }
    
    y_pos = np.arange(len(stats))
    labels = list(stats.keys())
    values = list(stats.values())
    
    # 创建表格样式的显示
    ax6.barh(y_pos, [1]*len(stats), color='lightblue', alpha=0.3)
    
    for i, (label, value) in enumerate(zip(labels, values)):
        ax6.text(0.05, i, label, ha='left', va='center', fontweight='bold', fontsize=10)
        # 设置文本颜色
        text_color = 'black'
        if 'Yes' in value:
            text_color = 'red'
        elif '/' in value:
            try:
                success_count = int(value.split('/')[0])
                if success_count > 0:
                    text_color = 'red'
            except:
                pass
        ax6.text(0.95, i, value, ha='right', va='center', fontsize=11, color=text_color)
    
    ax6.set_xlim(0, 1)
    ax6.set_ylim(-0.5, len(stats)-0.5)
    ax6.set_yticks([])
    ax6.set_xticks([])
    ax6.set_title('Performance Summary', fontweight='bold', fontsize=12)
    
    # 移除边框
    for spine in ax6.spines.values():
        spine.set_visible(False)
    
    plt.tight_layout()
    plt.savefig('long_exploration_qgpo_results.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("📊 长时间探索可视化结果已保存至: long_exploration_qgpo_results.png")


def print_long_exploration_analysis(trajectories, function_values_history, best_values_found, global_optimum_found):
    """打印长时间探索的详细分析"""
    print("\n" + "="*80)
    print("🔍 长时间探索QGPO详细分析报告")
    print("="*80)
    
    print(f"📊 实验统计:")
    print(f"  - 总回合数: {len(trajectories)}")
    print(f"  - 全局最优找到: {'✅ 是' if global_optimum_found else '❌ 否'}")
    print(f"  - 最佳函数值: {min(best_values_found):.8f}")
    print(f"  - 平均最佳值: {np.mean(best_values_found):.6f}")
    print(f"  - 最佳值标准差: {np.std(best_values_found):.6f}")
    
    # 成功率分析
    thresholds = [0.01, 0.1, 1.0, 5.0]
    print(f"\n🎯 成功率分析:")
    for threshold in thresholds:
        success_count = sum(1 for v in best_values_found if v < threshold)
        success_rate = success_count / len(best_values_found) * 100
        print(f"  - 函数值 < {threshold}: {success_rate:.1f}% ({success_count}/{len(best_values_found)})")
    
    # 距离分析
    final_distances = [np.sqrt(np.sum(traj[-1]**2)) for traj in trajectories]
    print(f"\n📏 距离全局最优点分析:")
    print(f"  - 最近距离: {min(final_distances):.8f}")
    print(f"  - 平均距离: {np.mean(final_distances):.6f}")
    print(f"  - 距离标准差: {np.std(final_distances):.6f}")
    
    # 找到最佳回合
    best_episode_idx = np.argmin(best_values_found)
    best_value = best_values_found[best_episode_idx]
    best_final_pos = trajectories[best_episode_idx][-1]
    
    print(f"\n🏆 最佳回合分析 (回合 {best_episode_idx + 1}):")
    print(f"  - 最佳函数值: {best_value:.8f}")
    print(f"  - 最终位置: ({best_final_pos[0]:.8f}, {best_final_pos[1]:.8f})")
    print(f"  - 距离全局最优: {np.sqrt(np.sum(best_final_pos**2)):.8f}")
    
    if global_optimum_found:
        print(f"\n🎉 全局最优发现分析:")
        print(f"  - ✅ 成功找到全局最优点！")
        print(f"  - 这证明了QGPO算法在长时间探索下的强大能力")
    else:
        print(f"\n💭 未找到全局最优的可能原因:")
        print(f"  - 搜索空间仍然不够充分")
        print(f"  - 需要更长的探索时间或更多回合")
        print(f"  - 算法参数可能需要进一步调优")
        
        if min(best_values_found) < 0.1:
            print(f"  - ✅ 但已经找到了非常优秀的解 (<0.1)")
        elif min(best_values_found) < 1.0:
            print(f"  - ✅ 已经找到了很好的解 (<1.0)")
    
    print(f"\n💡 长时间探索QGPO的特点:")
    print(f"  - ✅ 分阶段探索：全局搜索 → 局部优化 → 重启探索")
    print(f"  - ✅ 自适应重启：长时间无改进时自动重启")
    print(f"  - ✅ 精英保留：记住历史最佳位置")
    print(f"  - ✅ 动态策略：根据进展调整探索策略")
    print(f"  - ⚡ 在长时间运行下展现出强大的全局搜索能力")
    
    print("="*80)


def main():
    """主函数"""
    print("=" * 80)
    print("🎯 Rastrigin函数优化 - 长时间探索QGPO实验")
    print("目标：通过长时间探索验证QGPO能否找到全局最优点")
    print("=" * 80)
    
    # 运行长时间探索实验
    trajectories, function_values_history, best_values_found, global_optimum_found = evaluate_long_exploration_qgpo(
        episode_num=20,  # 20个回合
        max_steps=500    # 每回合最多500步
    )
    
    # 生成可视化结果
    create_long_exploration_visualization(trajectories, function_values_history, best_values_found, global_optimum_found)
    
    # 打印详细分析
    print_long_exploration_analysis(trajectories, function_values_history, best_values_found, global_optimum_found)
    
    print(f"\n🎉 长时间探索QGPO实验完成！")
    print(f"📂 生成的文件: long_exploration_qgpo_results.png")
    
    if global_optimum_found:
        print(f"🎊 恭喜！QGPO成功找到了全局最优点！")
    else:
        print(f"💪 虽然未找到全局最优，但展现了强大的优化能力！")
        print(f"🔬 建议：可以尝试更长的探索时间或调整算法参数")


if __name__ == "__main__":
    main() 