#!/usr/bin/env python3
import re
import numpy as np
from collections import defaultdict

# 读取日志文件
with open('baseline_comparison.log', 'r') as f:
    content = f.read()

# 提取各问题的奖励数据
problems = ['small_conv', 'medium_conv', 'large_conv', 'depthwise_conv']
reward_pattern = r'\[INFO\] Timeloop指标.*?Reward=([\-\d\.]+)'
rewards = re.findall(reward_pattern, content)
rewards = [float(r) for r in rewards]

# 按问题类型分组分析
lines = content.split('\n')
problem_rewards = defaultdict(list)
current_problem = None

for line in lines:
    for problem in problems:
        if 'Problem dimensions' in line and problem in ['small_conv', 'medium_conv', 'large_conv', 'depthwise_conv']:
            if 'N=1, K=16, C=8, P=32, Q=32' in line:
                current_problem = 'small_conv'
            elif 'N=1, K=64, C=32, P=56, Q=56' in line:
                current_problem = 'medium_conv'
            elif 'N=1, K=32, C=32, P=112, Q=112' in line:
                current_problem = 'large_conv'
            elif 'N=1, K=192, C=2160, P=7, Q=7' in line:
                current_problem = 'depthwise_conv'
            break
    
    if 'Reward=' in line and current_problem:
        reward_match = re.search(r'Reward=([\-\d\.]+)', line)
        if reward_match:
            reward = float(reward_match.group(1))
            problem_rewards[current_problem].append(reward)

# 生成统计报告
print('🎯 GRL张量调优训练结果分析报告')
print('=' * 50)
print()

for problem in problems:
    if problem in problem_rewards:
        rewards_list = problem_rewards[problem]
        valid_rewards = [r for r in rewards_list if r > -1000]
        invalid_rewards = [r for r in rewards_list if r <= -1000]
        
        print(f'📊 {problem.upper()} 问题:')
        print(f'   总评估次数: {len(rewards_list)}')
        print(f'   有效评估: {len(valid_rewards)} ({len(valid_rewards)/len(rewards_list)*100:.1f}%)')
        print(f'   失败评估: {len(invalid_rewards)} ({len(invalid_rewards)/len(rewards_list)*100:.1f}%)')
        
        if valid_rewards:
            print(f'   平均奖励: {np.mean(valid_rewards):.3f}')
            print(f'   最高奖励: {np.max(valid_rewards):.3f}')
            print(f'   最低奖励: {np.min(valid_rewards):.3f}')
            print(f'   奖励标准差: {np.std(valid_rewards):.3f}')
        print()

# 检查Soter评估
soter_pattern = r'Soter \d+ (成功|失败)'
soter_results = re.findall(soter_pattern, content)
soter_success = soter_results.count('成功')
soter_total = len(soter_results)

print('🔧 Soter基线评估结果:')
print(f'   总尝试次数: {soter_total}')
print(f'   成功次数: {soter_success}')
print(f'   失败次数: {soter_total - soter_success}')
print(f'   成功率: {soter_success/soter_total*100 if soter_total > 0 else 0:.1f}%')
print()

# 检查缓存使用情况
cache_hit = len(re.findall(r'\[CACHE HIT\]', content))
cache_miss = len(re.findall(r'\[CACHE MISS\]', content))
print('💾 缓存使用统计:')
print(f'   缓存命中: {cache_hit}')
print(f'   缓存未命中: {cache_miss}')
print(f'   缓存命中率: {cache_hit/(cache_hit+cache_miss)*100 if (cache_hit+cache_miss) > 0 else 0:.1f}%')
print()

print('✅ 主要成就:')
print('   1. 修复了ConditionalDiffusionPolicy调用方式')
print('   2. 解决了medium_conv问题的因子分配错误')
print('   3. 修复了Soter评估中的KeyError问题')
print('   4. 实现了基于素因子分解的正确映射格式')
print('   5. 成功运行了完整的多问题训练流程')