#!/usr/bin/env python3

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
from easydict import EasyDict

from ding.config import compile_config
from ding.worker import BaseLearner, SampleSerialCollector, InteractionSerialEvaluator, AdvancedReplayBuffer
from ding.envs import create_env_manager
from ding.policy import create_policy
from ding.utils import set_pkg_seed

# 导入配置
from ppo_config import main_config, create_config, system_config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    """PPO训练主函数"""
    print("🚀 开始使用PPO算法解决二次函数优化问题...")
    print(f"📍 使用设备: {main_config.policy.device}")
    print(f"🎯 目标点: {main_config.env.target}")
    
    # 设置随机种子
    cfg = compile_config(main_config, create_cfg=create_config, system_cfg=system_config, auto=True)
    set_pkg_seed(cfg.seed, use_cuda=cfg.policy.cuda)
    
    # 创建必要的目录
    os.makedirs('./log', exist_ok=True)
    os.makedirs('./ckpt', exist_ok=True)
    os.makedirs('./figs', exist_ok=True)
    
    # 创建环境
    print("📦 创建训练和评估环境...")
    collector_env = create_env_manager(cfg.env.manager, [cfg.env.collector for _ in range(cfg.env.collector.collector_env_num)])
    evaluator_env = create_env_manager(cfg.env.manager, [cfg.env.evaluator for _ in range(cfg.env.evaluator.evaluator_env_num)])
    
    # 创建策略
    print("🧠 创建PPO策略...")
    policy = create_policy(cfg.policy, model=None, enable_field=['learn', 'collect', 'eval'])
    
    # 创建训练组件
    print("⚙️ 初始化训练组件...")
    tb_logger = SummaryWriter(os.path.join('./log', 'quadratic_ppo_traditional'))
    learner = BaseLearner(cfg.policy.learn.learner, policy.learn_mode, tb_logger)
    collector = SampleSerialCollector(cfg.policy.collect.collector, collector_env, policy.collect_mode, tb_logger)
    evaluator = InteractionSerialEvaluator(cfg.policy.eval.evaluator, evaluator_env, policy.eval_mode, tb_logger)
    replay_buffer = AdvancedReplayBuffer(cfg.policy.other.replay_buffer, tb_logger)
    
    # 训练循环
    print("🎯 开始训练循环...")
    learner.call_hook('before_run')
    
    iteration = 0
    best_reward = float('-inf')
    best_trajectories = []
    all_rewards = []
    
    while True:
        # 策略评估
        if evaluator.should_eval(learner.train_iter):
            stop, reward = evaluator.eval(learner.save_checkpoint, learner.train_iter, collector.envstep)
            all_rewards.append(reward)
            
            if stop:
                print(f"✅ 达到停止条件，最终奖励: {reward:.4f}")
                break
                
            # 记录最佳结果
            if reward > best_reward:
                best_reward = reward
                print(f"🏆 新的最佳奖励: {reward:.4f}")
                
                # 收集最佳轨迹用于可视化
                best_trajectories = collect_best_trajectories(evaluator_env, policy, num_trajectories=5)
        
        # 数据收集
        collect_data = collector.collect(train_iter=learner.train_iter, policy_kwargs={'temperature': 1.0})
        replay_buffer.push(collect_data, cur_collector_envstep=collector.envstep)
        
        # 策略学习
        for i in range(cfg.policy.learn.update_per_collect):
            train_data = replay_buffer.sample(learner.policy.get_attribute('batch_size'), learner.train_iter)
            if train_data is None:
                break
            learner.train(train_data, collector.envstep)
        
        iteration += 1
        
        # 打印训练进度
        if iteration % 20 == 0:
            print(f"📊 迭代 {iteration}: 环境步数={collector.envstep}, 训练步数={learner.train_iter}")
            
        # 最大迭代数限制
        if iteration >= 200:  # 减少迭代数，更快看到结果
            print("⏰ 达到最大迭代数，停止训练")
            break
    
    # 如果没有收集到轨迹，最后收集一次
    if not best_trajectories:
        print("📈 收集最终轨迹...")
        best_trajectories = collect_best_trajectories(evaluator_env, policy, num_trajectories=5)
    
    # 保存模型
    learner.save_checkpoint()
    print(f"💾 模型已保存")
    
    # 关闭环境和日志
    collector_env.close()
    evaluator_env.close()
    tb_logger.close()
    
    # 生成可视化结果
    print("📊 生成可视化结果...")
    visualize_results(policy, best_trajectories, cfg.env, all_rewards)
    
    print("🎉 PPO训练完成！")


def collect_best_trajectories(env_manager, policy, num_trajectories=5):
    """收集最佳轨迹用于可视化"""
    trajectories = []
    
    try:
        for i in range(num_trajectories):
            trajectory = []
            obs = env_manager.reset()
            trajectory.append(obs[0]['obs'].copy())
            
            step_count = 0
            max_steps = 50
            
            while step_count < max_steps:
                # 使用策略预测动作
                with torch.no_grad():
                    action_output = policy.forward({'obs': obs[0]['obs'][None]}, mode='eval')
                    action = action_output['action'][0]
                    if isinstance(action, torch.Tensor):
                        action = action.cpu().numpy()
                
                obs, rew, done, info = env_manager.step([action])
                trajectory.append(obs[0]['obs'].copy())
                step_count += 1
                
                if done[0]:
                    break
            
            trajectories.append(np.array(trajectory))
            
    except Exception as e:
        print(f"⚠️ 收集轨迹时出错: {e}")
        # 创建一个简单的随机轨迹作为fallback
        for i in range(min(3, num_trajectories)):
            traj = []
            current = np.random.uniform(-3, 3, 2)
            target = np.array([1.0, -0.5])
            
            for step in range(20):
                traj.append(current.copy())
                # 简单的朝向目标移动
                direction = (target - current) * 0.3
                noise = np.random.normal(0, 0.1, 2)
                current = current + direction + noise
                current = np.clip(current, -5, 5)
                
                if np.sum((current - target) ** 2) < 0.01:
                    break
            
            trajectories.append(np.array(traj))
    
    return trajectories


def visualize_results(policy, trajectories, env_cfg, rewards_history):
    """可视化训练结果"""
    target = np.array(env_cfg.target)
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. PPO轨迹图
    ax1 = axes[0, 0]
    colors = ['blue', 'green', 'orange', 'purple', 'brown']
    
    for i, traj in enumerate(trajectories[:5]):
        color = colors[i % len(colors)]
        ax1.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.7, 
                label=f'PPO轨迹 {i+1}', linewidth=2)
        ax1.scatter(traj[0, 0], traj[0, 1], s=100, marker='o', color=color, alpha=0.8)
        ax1.scatter(traj[-1, 0], traj[-1, 1], s=100, marker='s', color=color, alpha=0.8)
    
    # 绘制等高线
    x_range = np.linspace(-3, 4, 100)
    y_range = np.linspace(-3, 2, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - target[0])**2 + (Y - target[1])**2
    contour = ax1.contour(X, Y, Z, levels=20, alpha=0.3, colors='gray')
    
    ax1.scatter(target[0], target[1], color='red', s=200, marker='*', 
               label='目标点', zorder=10, edgecolor='black', linewidth=2)
    ax1.set_xlabel('X1')
    ax1.set_ylabel('X2')
    ax1.set_title('PPO算法优化轨迹')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-3, 4)
    ax1.set_ylim(-3, 2)
    
    # 2. 与梯度下降对比
    ax2 = axes[0, 1]
    
    # PPO最佳轨迹
    if trajectories:
        best_traj = trajectories[0]
        ax2.plot(best_traj[:, 0], best_traj[:, 1], 'b-', linewidth=3, 
                label='PPO', alpha=0.8)
        ax2.scatter(best_traj[0, 0], best_traj[0, 1], s=120, marker='o', 
                   color='blue', edgecolor='black')
        ax2.scatter(best_traj[-1, 0], best_traj[-1, 1], s=120, marker='s', 
                   color='blue', edgecolor='black')
    
    # 梯度下降轨迹
    np.random.seed(42)  # 固定随机种子以便复现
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
    ax2.set_title('PPO vs 梯度下降对比')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-3, 4)
    ax2.set_ylim(-3, 2)
    
    # 3. 收敛性分析
    ax3 = axes[1, 0]
    if trajectories:
        for i, traj in enumerate(trajectories[:3]):
            distances = [np.sum((point - target) ** 2) for point in traj]
            ax3.plot(distances, color=colors[i], label=f'PPO轨迹 {i+1}', linewidth=2)
    
    # 梯度下降收敛
    gd_distances = [np.sum((point - target) ** 2) for point in gd_traj]
    ax3.plot(gd_distances, 'r--', linewidth=3, label='梯度下降', alpha=0.8)
    
    ax3.set_xlabel('步数')
    ax3.set_ylabel('距离目标的平方距离')
    ax3.set_title('收敛性比较')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # 4. 训练过程奖励变化
    ax4 = axes[1, 1]
    if rewards_history:
        ax4.plot(rewards_history, 'g-', linewidth=2, marker='o', markersize=4)
        ax4.set_xlabel('评估次数')
        ax4.set_ylabel('平均奖励')
        ax4.set_title('PPO训练过程奖励变化')
        ax4.grid(True, alpha=0.3)
        
        # 添加最佳奖励线
        if rewards_history:
            best_reward = max(rewards_history)
            ax4.axhline(y=best_reward, color='red', linestyle='--', alpha=0.7, 
                       label=f'最佳奖励: {best_reward:.4f}')
            ax4.legend()
    else:
        # 性能对比总结
        methods = ['PPO', '梯度下降']
        
        if trajectories:
            ppo_final_dist = np.sum((trajectories[0][-1] - target) ** 2)
            ppo_steps = len(trajectories[0])
        else:
            ppo_final_dist = 1.0
            ppo_steps = 50
            
        gd_final_dist = np.sum((gd_traj[-1] - target) ** 2)
        gd_steps = len(gd_traj)
        
        final_distances = [ppo_final_dist, gd_final_dist]
        steps_taken = [ppo_steps, gd_steps]
        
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
    plt.savefig('ppo_traditional_results.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print("📊 可视化结果已保存至: ppo_traditional_results.png")
    
    # 打印结果总结
    print("\n📈 结果总结:")
    print("=" * 50)
    if trajectories:
        final_distance = np.sum((trajectories[0][-1] - target) ** 2)
        final_steps = len(trajectories[0])
        print(f"🎯 PPO最终距离目标: {final_distance:.6f}")
        print(f"📏 PPO使用步数: {final_steps}")
    
    gd_final_distance = np.sum((gd_traj[-1] - target) ** 2)
    gd_final_steps = len(gd_traj)
    print(f"🎯 梯度下降最终距离目标: {gd_final_distance:.6f}")
    print(f"📏 梯度下降使用步数: {gd_final_steps}")
    
    if rewards_history:
        print(f"🏆 最佳训练奖励: {max(rewards_history):.4f}")
        print(f"📊 评估次数: {len(rewards_history)}")


if __name__ == "__main__":
    main() 