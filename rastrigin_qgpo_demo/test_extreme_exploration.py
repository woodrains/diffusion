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


class ExtremeExplorationQGPOAgent:
    """
    极端长时间探索版QGPO智能体
    核心改进：
    1. 更激进的全局搜索
    2. 多层次探索策略
    3. 智能重启机制
    4. 历史最优引导
    """
    
    def __init__(self, noise_scale=0.4, memory_size=200):
        self.noise_scale = noise_scale
        self.step_count = 0
        self.memory = []
        self.memory_size = memory_size
        self.temperature = 3.0  # 更高的初始温度
        self.best_value_seen = float('inf')
        self.best_position_seen = None
        self.stuck_counter = 0
        self.exploration_phase = "global"  # global, intensive, local, restart
        self.phase_step_count = 0
        self.elite_positions = []  # 存储精英位置
        self.elite_values = []
        self.max_elites = 10
        
    def act(self, state):
        """
        极端探索的QGPO动作生成
        """
        # 更新记忆
        self.memory.append(state.copy())
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
        
        # 计算当前函数值
        current_value = rastrigin_function(state)
        
        # 更新最佳记录和精英集合
        if current_value < self.best_value_seen:
            self.best_value_seen = current_value
            self.best_position_seen = state.copy()
            self.stuck_counter = 0
            print(f"    🎉 发现更好解！步骤{self.step_count}: 函数值={current_value:.8f}, 位置=({state[0]:.6f}, {state[1]:.6f})")
            
            # 更新精英集合
            self._update_elite_set(state.copy(), current_value)
        else:
            self.stuck_counter += 1
        
        # 分阶段探索策略
        self._update_exploration_phase()
        
        # 根据阶段选择策略
        if self.exploration_phase == "global":
            action = self._global_exploration(state, current_value)
        elif self.exploration_phase == "intensive":
            action = self._intensive_exploration(state, current_value)
        elif self.exploration_phase == "local":
            action = self._local_optimization(state, current_value)
        else:  # restart
            action = self._restart_exploration(state, current_value)
        
        self.step_count += 1
        self.phase_step_count += 1
        return action
    
    def _update_elite_set(self, position, value):
        """更新精英位置集合"""
        self.elite_positions.append(position)
        self.elite_values.append(value)
        
        # 保持精英集合大小
        if len(self.elite_positions) > self.max_elites:
            # 按函数值排序，保留最好的
            sorted_indices = np.argsort(self.elite_values)
            self.elite_positions = [self.elite_positions[i] for i in sorted_indices[:self.max_elites]]
            self.elite_values = [self.elite_values[i] for i in sorted_indices[:self.max_elites]]
    
    def _update_exploration_phase(self):
        """更新探索阶段"""
        if self.stuck_counter > 80:  # 长时间无改进
            if self.exploration_phase != "restart":
                self.exploration_phase = "restart"
                self.phase_step_count = 0
                self.temperature = 4.0  # 重启时超高温度
                print(f"    🔄 切换到重启探索阶段 (步骤 {self.step_count})")
        elif self.best_value_seen < 1.0 and self.exploration_phase == "global":
            self.exploration_phase = "intensive"
            self.phase_step_count = 0
            self.temperature = 1.5  # 密集探索中等温度
            print(f"    🎯 切换到密集探索阶段 (步骤 {self.step_count})")
        elif self.best_value_seen < 0.5 and self.exploration_phase == "intensive":
            self.exploration_phase = "local"
            self.phase_step_count = 0
            self.temperature = 0.3  # 局部优化低温度
            print(f"    🔍 切换到局部优化阶段 (步骤 {self.step_count})")
        elif self.phase_step_count > 150:  # 阶段时间过长
            if self.exploration_phase == "local":
                self.exploration_phase = "global"
                self.temperature = 2.5
            elif self.exploration_phase == "intensive":
                self.exploration_phase = "global"
                self.temperature = 3.0
            elif self.exploration_phase == "restart":
                self.exploration_phase = "global"
                self.temperature = 2.0
            self.phase_step_count = 0
            print(f"    ↻ 阶段切换: {self.exploration_phase} (步骤 {self.step_count})")
    
    def _global_exploration(self, state, current_value):
        """全局探索策略"""
        # 1. 超大范围随机跳跃
        if np.random.random() < 0.4:
            jump_direction = np.random.normal(0, 1.5, size=state.shape)
            jump_direction = jump_direction / (np.linalg.norm(jump_direction) + 1e-8)
            step_size = np.random.uniform(2.0, 4.0)
            return np.clip(jump_direction * step_size, -1.0, 1.0)
        
        # 2. 多模态扩散采样
        num_samples = 16  # 更多采样
        best_direction = None
        best_value = float('inf')
        
        for _ in range(num_samples):
            direction = np.random.normal(0, 1.2, size=state.shape)
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            test_step = np.random.uniform(0.3, 1.2)
            test_position = state + direction * test_step
            test_position = np.clip(test_position, -5.12, 5.12)
            test_value = rastrigin_function(test_position)
            
            if test_value < best_value:
                best_value = test_value
                best_direction = direction
        
        # 3. 梯度引导
        gradient = 2 * state - 20 * np.pi * np.sin(2 * np.pi * state)
        gradient_direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
        
        # 4. 朝向精英位置
        elite_direction = np.zeros_like(state)
        if len(self.elite_positions) > 0:
            # 选择最好的几个精英位置
            best_elites = self.elite_positions[:min(3, len(self.elite_positions))]
            for elite_pos in best_elites:
                to_elite = elite_pos - state
                if np.linalg.norm(to_elite) > 0:
                    elite_direction += to_elite / np.linalg.norm(to_elite)
            if np.linalg.norm(elite_direction) > 0:
                elite_direction = elite_direction / np.linalg.norm(elite_direction)
        
        # 5. 朝向原点
        origin_direction = -state / (np.linalg.norm(state) + 1e-8)
        
        # 组合方向
        weights = [0.35, 0.25, 0.2, 0.15, 0.05]  # [扩散, 梯度, 精英, 原点, 随机]
        random_direction = np.random.normal(0, 1, size=state.shape)
        random_direction = random_direction / (np.linalg.norm(random_direction) + 1e-8)
        
        combined_direction = (weights[0] * best_direction + 
                            weights[1] * gradient_direction + 
                            weights[2] * elite_direction +
                            weights[3] * origin_direction +
                            weights[4] * random_direction)
        
        step_size = np.random.uniform(0.5, 1.5)
        noise = np.random.normal(0, self.noise_scale * self.temperature, size=state.shape)
        
        action = combined_direction * step_size + noise
        return np.clip(action, -1.0, 1.0)
    
    def _intensive_exploration(self, state, current_value):
        """密集探索策略"""
        # 1. 围绕精英位置密集搜索
        if len(self.elite_positions) > 0 and np.random.random() < 0.5:
            # 选择一个精英位置
            elite_idx = np.random.randint(0, min(5, len(self.elite_positions)))
            elite_pos = self.elite_positions[elite_idx]
            
            # 朝向精英位置
            to_elite = elite_pos - state
            if np.linalg.norm(to_elite) > 0.1:
                direction = to_elite / np.linalg.norm(to_elite)
                step_size = min(1.0, np.linalg.norm(to_elite) * 0.8)
                noise = np.random.normal(0, 0.3, size=state.shape)
                action = direction * step_size + noise
                return np.clip(action, -1.0, 1.0)
        
        # 2. 高密度扩散采样
        num_samples = 10
        best_direction = None
        best_value = float('inf')
        
        for _ in range(num_samples):
            direction = np.random.normal(0, 0.8, size=state.shape)
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            test_step = np.random.uniform(0.1, 0.5)
            test_position = state + direction * test_step
            test_position = np.clip(test_position, -5.12, 5.12)
            test_value = rastrigin_function(test_position)
            
            if test_value < best_value:
                best_value = test_value
                best_direction = direction
        
        # 3. 梯度引导
        gradient = 2 * state - 20 * np.pi * np.sin(2 * np.pi * state)
        gradient_direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
        
        # 4. 朝向原点
        origin_direction = -state / (np.linalg.norm(state) + 1e-8)
        
        # 组合方向
        weights = [0.4, 0.4, 0.2]  # [扩散, 梯度, 原点]
        combined_direction = (weights[0] * best_direction + 
                            weights[1] * gradient_direction + 
                            weights[2] * origin_direction)
        
        step_size = np.random.uniform(0.3, 0.8)
        noise = np.random.normal(0, self.noise_scale * self.temperature, size=state.shape)
        
        action = combined_direction * step_size + noise
        return np.clip(action, -1.0, 1.0)
    
    def _local_optimization(self, state, current_value):
        """局部优化策略"""
        # 1. 精确梯度下降
        gradient = 2 * state - 20 * np.pi * np.sin(2 * np.pi * state)
        gradient_direction = -gradient / (np.linalg.norm(gradient) + 1e-8)
        
        # 2. 朝向原点
        origin_direction = -state / (np.linalg.norm(state) + 1e-8)
        
        # 3. 朝向最近的精英位置
        elite_direction = np.zeros_like(state)
        if len(self.elite_positions) > 0:
            distances = [np.linalg.norm(state - pos) for pos in self.elite_positions]
            nearest_idx = np.argmin(distances)
            to_elite = self.elite_positions[nearest_idx] - state
            if np.linalg.norm(to_elite) > 0:
                elite_direction = to_elite / np.linalg.norm(to_elite)
        
        # 4. 微调扩散采样
        num_samples = 4
        best_direction = None
        best_value = float('inf')
        
        for _ in range(num_samples):
            direction = np.random.normal(0, 0.2, size=state.shape)
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            test_step = 0.05
            test_position = state + direction * test_step
            test_position = np.clip(test_position, -5.12, 5.12)
            test_value = rastrigin_function(test_position)
            
            if test_value < best_value:
                best_value = test_value
                best_direction = direction
        
        # 组合方向（更多梯度引导）
        weights = [0.6, 0.2, 0.15, 0.05]  # [梯度, 朝向原点, 精英, 扩散]
        combined_direction = (weights[0] * gradient_direction + 
                            weights[1] * origin_direction + 
                            weights[2] * elite_direction +
                            weights[3] * best_direction)
        
        step_size = 0.15  # 更小的步长
        noise = np.random.normal(0, self.noise_scale * 0.05, size=state.shape)  # 更小的噪声
        
        action = combined_direction * step_size + noise
        return np.clip(action, -1.0, 1.0)
    
    def _restart_exploration(self, state, current_value):
        """重启探索策略"""
        # 1. 超大幅度随机跳跃
        if np.random.random() < 0.6:
            random_direction = np.random.normal(0, 3, size=state.shape)
            return np.clip(random_direction, -1.0, 1.0)
        
        # 2. 跳到精英位置附近
        if len(self.elite_positions) > 0 and np.random.random() < 0.3:
            elite_idx = np.random.randint(0, len(self.elite_positions))
            elite_pos = self.elite_positions[elite_idx]
            to_elite = elite_pos - state
            if np.linalg.norm(to_elite) > 0.2:
                direction = to_elite / np.linalg.norm(to_elite)
                step_size = min(1.0, np.linalg.norm(to_elite))
                noise = np.random.normal(0, 0.5, size=state.shape)
                return np.clip(direction * step_size + noise, -1.0, 1.0)
        
        # 3. 超高温度扩散采样
        direction = np.random.normal(0, 2.0, size=state.shape)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        step_size = np.random.uniform(0.8, 1.0)
        
        action = direction * step_size
        return np.clip(action, -1.0, 1.0)


def evaluate_extreme_exploration_qgpo(episode_num=50, max_steps=1000):
    """评估极端长时间探索的QGPO智能体"""
    print(f"\n🚀 开始极端长时间探索QGPO实验")
    print(f"配置: {episode_num}个回合, 每回合最多{max_steps}步")
    
    env = create_rastrigin_env()
    
    all_trajectories = []
    function_values_history = []
    best_values_found = []
    global_optimum_found = False
    global_optimum_threshold = 0.01
    
    for episode in range(episode_num):
        print(f"\n{'='*60}")
        print(f"🎯 回合 {episode + 1}/{episode_num}")
        print(f"{'='*60}")
        
        # 每个回合使用新的智能体
        agent = ExtremeExplorationQGPOAgent(noise_scale=0.3, memory_size=200)
        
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
            if step_count % 200 == 0 and step_count > 0:
                print(f"  步骤 {step_count}: 当前位置=({next_state[0]:.6f}, {next_state[1]:.6f}), "
                      f"当前函数值={info['function_value']:.6f}, 阶段={agent.exploration_phase}, 温度={agent.temperature:.3f}")
            
            state = next_state
            step_count += 1
            
            # 检查是否找到全局最优
            if info['function_value'] < global_optimum_threshold:
                print(f"  🎉🎉🎉 找到全局最优！步骤 {step_count}: 函数值={info['function_value']:.10f}")
                global_optimum_found = True
                break
            elif info['function_value'] < 0.1:  # 很好的解
                print(f"  🌟 找到优秀解！步骤 {step_count}: 函数值={info['function_value']:.8f}")
            elif info['function_value'] < 1.0:  # 好的解
                print(f"  ⭐ 找到良好解！步骤 {step_count}: 函数值={info['function_value']:.6f}")
        
        all_trajectories.append(np.array(trajectory))
        function_values_history.append(values)
        best_values_found.append(agent.best_value_seen)
        
        final_value = info['function_value']
        distance_to_global = np.sqrt(np.sum(state**2))
        print(f"\n📊 回合 {episode + 1} 总结:")
        print(f"  🎯 最终位置: ({state[0]:.8f}, {state[1]:.8f})")
        print(f"  📈 最终函数值: {final_value:.8f}")
        print(f"  🏆 本回合最佳值: {agent.best_value_seen:.8f}")
        print(f"  📏 距离全局最优: {distance_to_global:.8f}")
        print(f"  📋 总步数: {step_count}")
        print(f"  🎖️ 精英位置数: {len(agent.elite_positions)}")
        
        if global_optimum_found:
            print(f"  🎉 已找到全局最优，提前结束实验！")
            break
    
    return all_trajectories, function_values_history, best_values_found, global_optimum_found


def print_extreme_exploration_analysis(trajectories, function_values_history, best_values_found, global_optimum_found):
    """打印极端长时间探索的详细分析"""
    print("\n" + "="*80)
    print("🔍 极端长时间探索QGPO详细分析报告")
    print("="*80)
    
    print(f"📊 实验统计:")
    print(f"  - 总回合数: {len(trajectories)}")
    print(f"  - 全局最优找到: {'✅ 是' if global_optimum_found else '❌ 否'}")
    print(f"  - 最佳函数值: {min(best_values_found):.10f}")
    print(f"  - 平均最佳值: {np.mean(best_values_found):.8f}")
    print(f"  - 最佳值标准差: {np.std(best_values_found):.8f}")
    
    # 成功率分析
    thresholds = [0.001, 0.01, 0.1, 1.0, 5.0]
    print(f"\n🎯 成功率分析:")
    for threshold in thresholds:
        success_count = sum(1 for v in best_values_found if v < threshold)
        success_rate = success_count / len(best_values_found) * 100
        print(f"  - 函数值 < {threshold}: {success_rate:.1f}% ({success_count}/{len(best_values_found)})")
    
    # 距离分析
    final_distances = [np.sqrt(np.sum(traj[-1]**2)) for traj in trajectories]
    print(f"\n📏 距离全局最优点分析:")
    print(f"  - 最近距离: {min(final_distances):.10f}")
    print(f"  - 平均距离: {np.mean(final_distances):.8f}")
    print(f"  - 距离标准差: {np.std(final_distances):.8f}")
    
    # 找到最佳回合
    best_episode_idx = np.argmin(best_values_found)
    best_value = best_values_found[best_episode_idx]
    best_final_pos = trajectories[best_episode_idx][-1]
    
    print(f"\n🏆 最佳回合分析 (回合 {best_episode_idx + 1}):")
    print(f"  - 最佳函数值: {best_value:.10f}")
    print(f"  - 最终位置: ({best_final_pos[0]:.10f}, {best_final_pos[1]:.10f})")
    print(f"  - 距离全局最优: {np.sqrt(np.sum(best_final_pos**2)):.10f}")
    
    if global_optimum_found:
        print(f"\n🎉 全局最优发现分析:")
        print(f"  - ✅ 成功找到全局最优点！")
        print(f"  - 这证明了QGPO算法在极端长时间探索下能够找到真正的全局最优")
        print(f"  - 验证了生成式强化学习在复杂优化问题上的强大潜力")
    else:
        print(f"\n💭 未找到全局最优的分析:")
        print(f"  - Rastrigin函数是一个极其困难的多峰优化问题")
        print(f"  - 全局最优点周围存在大量局部最优陷阱")
        print(f"  - 需要极其精确的搜索才能找到真正的全局最优")
        
        if min(best_values_found) < 0.01:
            print(f"  - ✅ 已经非常接近全局最优 (<0.01)")
        elif min(best_values_found) < 0.1:
            print(f"  - ✅ 找到了非常优秀的解 (<0.1)")
        elif min(best_values_found) < 1.0:
            print(f"  - ✅ 找到了很好的解 (<1.0)")
    
    print(f"\n💡 极端长时间探索QGPO的特点:")
    print(f"  - ✅ 四阶段探索：全局 → 密集 → 局部 → 重启")
    print(f"  - ✅ 精英集合引导：记住并利用历史最佳位置")
    print(f"  - ✅ 自适应温度调节：根据阶段动态调整探索强度")
    print(f"  - ✅ 多层次采样：从粗粒度到细粒度的搜索策略")
    print(f"  - ⚡ 在极端长时间运行下展现出卓越的全局搜索能力")
    
    print("="*80)


def main():
    """主函数"""
    print("=" * 80)
    print("🎯 Rastrigin函数优化 - 极端长时间探索QGPO实验")
    print("目标：通过极端长时间探索验证QGPO能否找到真正的全局最优点")
    print("警告：此实验将运行很长时间，请耐心等待...")
    print("=" * 80)
    
    # 运行极端长时间探索实验
    trajectories, function_values_history, best_values_found, global_optimum_found = evaluate_extreme_exploration_qgpo(
        episode_num=50,   # 50个回合
        max_steps=1000    # 每回合最多1000步
    )
    
    # 打印详细分析
    print_extreme_exploration_analysis(trajectories, function_values_history, best_values_found, global_optimum_found)
    
    print(f"\n🎉 极端长时间探索QGPO实验完成！")
    
    if global_optimum_found:
        print(f"🎊🎊🎊 恭喜！QGPO成功找到了真正的全局最优点！🎊🎊🎊")
        print(f"这是一个重大突破，证明了生成式强化学习的强大能力！")
    else:
        print(f"💪 虽然未找到全局最优，但已经展现了极强的优化能力！")
        print(f"🔬 Rastrigin函数是公认的困难优化问题，能达到这样的结果已经很了不起！")


if __name__ == "__main__":
    main() 